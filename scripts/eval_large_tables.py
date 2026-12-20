"""Evaluate generalization to larger tables (5,000-6,000 rows, 5-6x larger than r1000 benchmark)
with ZERO retraining on RTX 4060 (strict FP32).

Evaluates 6 real-world OpenML datasets (3 large regression + 3 large classification) at up to
6,000 rows (3-fold CV: 4,000 train / 2,000 test rows per fold) under Clean, MCAR 30%, and
MNAR Informative 30%, comparing Official TabICLv2 (B0), OmniTabICL (M1/M4 for reg, M3 for clf),
and LightGBM Native NaN.

Outputs:
  - results/eval_large_tables.json
  - results/summary_large_tables.md
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import _subsample  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness, prep_for_xgb  # noqa: E402

RES_DIR = REPO_ROOT / "results"

# 3 large OpenML regression datasets + 3 large OpenML classification datasets (all >= 6,000 raw rows)
LARGE_REG_DATASETS = [
    ("elevators", 216),     # 16,599 rows, 18 cols
    ("pol", 201),           # 15,000 rows, 48 cols (26 active)
    ("puma8NH", 225),       # 8,192 rows, 8 cols
]
LARGE_CLF_DATASETS = [
    ("electricity", 151),   # 45,312 rows, 8 cols
    ("adult", 1590),        # 48,842 rows, 14 cols
    ("bank-marketing", 1461),  # 45,211 rows, 16 cols
]


def _load_openml_dataset(name: str, did: int, task: str, max_rows: int = 6000, seed: int = 42):
    import openml

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = openml.datasets.get_dataset(did, download_data=True)
        X_df, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    valid_y = ~pd.isna(y)
    if not valid_y.all():
        X_df = X_df.loc[valid_y].reset_index(drop=True)
        y = y.loc[valid_y].reset_index(drop=True)
    if task == "clf":
        y_arr = LabelEncoder().fit_transform(np.asarray(y).astype(str))
        Xs, ys = _subsample(X_df, y_arr, max_rows, seed, stratified=True)
    else:
        y_arr = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=np.float32)
        fin = np.isfinite(y_arr)
        X_df, y_arr = X_df.iloc[fin].reset_index(drop=True), y_arr[fin]
        Xs, ys = _subsample(X_df, y_arr, max_rows, seed, stratified=False)
    return {"name": name, "X": Xs.reset_index(drop=True), "y": ys, "rows": len(ys), "cols": Xs.shape[1]}


def eval_large_reg(datasets: list[dict], regimes: list[str], device: str, folds: int = 3, seed: int = 42):
    print("\n=== Large-Table REG Generalization (6,000 rows, 3-fold CV, nRMSE ↓) ===", flush=True)
    models_spec = [
        ("Official TabICLv2 (B0)", None),
        ("OmniTabICL M1 (5k)", RES_DIR / "runs" / "m1_reg" / "step-05000.pt"),
        ("OmniTabICL M4 (+Fourier, 5k)", RES_DIR / "runs" / "m4_reg" / "step-05000.pt"),
        ("LightGBM Native NaN", "lgbm"),
    ]
    out = {}
    for label, ckpt in models_spec:
        inf = None
        if ckpt is None:
            cfg = MissTabICLConfig(task="reg", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
            m = MissTabICL.from_official(cfg, device=device)
            inf = MissTabICLInferencer(m, n_estimators=2, device=device, seed=seed)
        elif ckpt != "lgbm":
            m, _ = MissTabICL.load_delta(str(ckpt), device=device)
            inf = MissTabICLInferencer(m, n_estimators=2, device=device, seed=seed)

        res_m = {}
        for reg in regimes:
            per = []
            for idx_ds, ds in enumerate(datasets):
                X_m, _ = inject_missingness(ds["X"], ds["y"], reg, seed=seed + idx_ds * 17)
                kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
                nrmses = []
                for tr_idx, te_idx in kf.split(np.zeros(len(ds["y"]))):
                    X_tr, X_te = _pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx)
                    y_tr, y_te = ds["y"][tr_idx], ds["y"][te_idx]
                    if ckpt == "lgbm":
                        Xtr_n, Xte_n = prep_for_xgb(X_tr, X_te)
                        mdl = lgb.LGBMRegressor(
                            n_estimators=200, max_depth=6, num_leaves=31, learning_rate=0.05,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            random_state=seed, n_jobs=4, verbose=-1,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            mdl.fit(Xtr_n, y_tr)
                            pred = mdl.predict(Xte_n)
                    else:
                        pred = inf.predict(X_tr, y_tr, X_te)
                    rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
                    sd = float(np.std(y_te)) + 1e-12
                    nrmses.append(rmse / sd)
                per.append({"name": ds["name"], "rows": ds["rows"], "cols": ds["cols"], "nrmse": float(np.mean(nrmses))})
            res_m[reg] = {"mean_nrmse": float(np.mean([p["nrmse"] for p in per])), "per_dataset": per}
            print(f"  [{label:28s}] {reg:20s} nRMSE={res_m[reg]['mean_nrmse']:.4f}", flush=True)
        out[label] = res_m
        del inf
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def eval_large_clf(datasets: list[dict], regimes: list[str], device: str, folds: int = 3, seed: int = 42):
    print("\n=== Large-Table CLF Generalization (6,000 rows, 3-fold CV, ROC-AUC ↑) ===", flush=True)
    models_spec = [
        ("Official TabICLv2 (B0)", None),
        ("OmniTabICL M3 (+CCMM, 5k)", RES_DIR / "runs" / "m3_clf" / "step-05000.pt"),
        ("LightGBM Native NaN", "lgbm"),
    ]
    out = {}
    for label, ckpt in models_spec:
        inf = None
        if ckpt is None:
            cfg = MissTabICLConfig(task="clf", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
            m = MissTabICL.from_official(cfg, device=device)
            inf = MissTabICLInferencer(m, n_estimators=2, device=device, seed=seed)
        elif ckpt != "lgbm":
            m, _ = MissTabICL.load_delta(str(ckpt), device=device)
            inf = MissTabICLInferencer(m, n_estimators=2, device=device, seed=seed)

        res_m = {}
        for reg in regimes:
            per = []
            for idx_ds, ds in enumerate(datasets):
                X_m, _ = inject_missingness(ds["X"], ds["y"], reg, seed=seed + idx_ds * 17)
                skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
                aucs = []
                n_c = int(len(np.unique(ds["y"])))
                for tr_idx, te_idx in skf.split(np.zeros(len(ds["y"])), ds["y"]):
                    X_tr, X_te = _pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx)
                    y_tr, y_te = ds["y"][tr_idx], ds["y"][te_idx]
                    if ckpt == "lgbm":
                        Xtr_n, Xte_n = prep_for_xgb(X_tr, X_te)
                        mdl = lgb.LGBMClassifier(
                            n_estimators=200, max_depth=6, num_leaves=31, learning_rate=0.05,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            random_state=seed, n_jobs=4, verbose=-1,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            mdl.fit(Xtr_n, y_tr)
                            proba = mdl.predict_proba(Xte_n)[:, :n_c]
                    else:
                        proba = inf.predict_proba(X_tr, y_tr, X_te)[:, :n_c]
                    if n_c == 2:
                        aucs.append(roc_auc_score(y_te, proba[:, 1]))
                    else:
                        aucs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
                per.append({"name": ds["name"], "rows": ds["rows"], "cols": ds["cols"], "auc": float(np.mean(aucs))})
            res_m[reg] = {"mean_auc": float(np.mean([p["auc"] for p in per])), "per_dataset": per}
            print(f"  [{label:28s}] {reg:20s} AUC={res_m[reg]['mean_auc']:.4f}", flush=True)
        out[label] = res_m
        del inf
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    regimes = ["clean", "mcar_30", "mnar_informative_30"]

    reg_ds = [_load_openml_dataset(n, did, "reg", max_rows=6000) for n, did in LARGE_REG_DATASETS]
    clf_ds = [_load_openml_dataset(n, did, "clf", max_rows=6000) for n, did in LARGE_CLF_DATASETS]
    print("Loaded REG:", [(d["name"], d["rows"], d["cols"]) for d in reg_ds], flush=True)
    print("Loaded CLF:", [(d["name"], d["rows"], d["cols"]) for d in clf_ds], flush=True)

    res = {
        "reg": eval_large_reg(reg_ds, regimes, device=device),
        "clf": eval_large_clf(clf_ds, regimes, device=device),
    }

    lines = ["# Large-Table Generalization (6,000 rows, 3-fold CV, zero retraining)\n"]
    lines.append("## 3 Large Regression Datasets (`elevators`, `pol`, `puma8NH`, Mean nRMSE ↓)\n")
    lines.append("| Model | Clean | MCAR 30% | MNAR Inform. 30% |")
    lines.append("|---|---:|---:|---:|")
    b0_r = res["reg"]["Official TabICLv2 (B0)"]
    for lbl, r_d in res["reg"].items():
        cells = []
        for r in regimes:
            v = r_d[r]["mean_nrmse"]
            if lbl.startswith("Official"):
                cells.append(f"{v:.4f}")
            else:
                cells.append(f"{v:.4f} ({v - b0_r[r]['mean_nrmse']:+.4f})")
        lines.append(f"| {lbl} | " + " | ".join(cells) + " |")

    lines.append("\n## 3 Large Classification Datasets (`electricity`, `adult`, `bank-marketing`, Mean ROC-AUC ↑)\n")
    lines.append("| Model | Clean | MCAR 30% | MNAR Inform. 30% |")
    lines.append("|---|---:|---:|---:|")
    b0_c = res["clf"]["Official TabICLv2 (B0)"]
    for lbl, c_d in res["clf"].items():
        cells = []
        for r in regimes:
            v = c_d[r]["mean_auc"]
            if lbl.startswith("Official"):
                cells.append(f"{v:.4f}")
            else:
                cells.append(f"{v:.4f} ({v - b0_c[r]['mean_auc']:+.4f})")
        lines.append(f"| {lbl} | " + " | ".join(cells) + " |")

    md_text = "\n".join(lines) + "\n"
    (RES_DIR / "eval_large_tables.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES_DIR / "summary_large_tables.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
