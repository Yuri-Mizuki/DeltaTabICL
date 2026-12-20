"""End-to-end 'Impute-then-Predict' baseline vs OmniTabICL on the 11 TabArena Regression Datasets.

Tests the exact reviewer question:
  "Since KNNImputer / MissForest achieve lower pure-imputation RMSE than CCMM, does simply
   imputing missing numerical values first and then feeding the imputed table to frozen
   Official TabICLv2 (B0) beat end-to-end OmniTabICL (M1 / M4)?"

Uses the EXACT same 11 TabArena regression datasets, 5-fold splits, missingness regimes, and
deterministic seeds (`seed + idx_ds * 17`) as `eval_miss.py --task reg --suite full`.
Leak-free: imputers are fit strictly on each fold's training split numeric columns.

Outputs:
  - results/eval_impute_then_predict_reg.json
  - results/summary_impute_then_predict_reg.md
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def _impute_fold_numeric(X_tr, X_te, method: str, seed: int):
    """Leak-free imputation of numeric columns (fit on X_tr only, fill NaNs in X_tr & X_te)."""
    is_df = isinstance(X_tr, pd.DataFrame)
    if is_df:
        num_cols = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c]) and not pd.api.types.is_bool_dtype(X_tr[c])]
        if not num_cols:
            return X_tr, X_te, 0.0
        tr_num = X_tr[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        te_num = X_te[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    else:
        tr_num = np.asarray(X_tr, dtype=np.float32).copy()
        te_num = np.asarray(X_te, dtype=np.float32).copy()

    # Handle columns that are 100% NaN in train fold
    valid_c = np.isfinite(tr_num).any(axis=0)
    if not valid_c.any() or (np.isfinite(tr_num[:, valid_c]).all() and np.isfinite(te_num[:, valid_c]).all()):
        return X_tr, X_te, 0.0

    tr_v = tr_num[:, valid_c]
    te_v = te_num[:, valid_c]
    mu = np.nanmean(tr_v, axis=0, keepdims=True)
    sd = np.nanstd(tr_v, axis=0, keepdims=True) + 1e-6
    tr_s = (tr_v - mu) / sd
    te_s = (te_v - mu) / sd

    n_near = min(20, tr_s.shape[1] - 1) if tr_s.shape[1] > 1 else None
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "knn5":
            imp = KNNImputer(n_neighbors=5)
        elif method == "mice":
            imp = IterativeImputer(max_iter=10, n_nearest_features=n_near, min_value=-5.0, max_value=5.0, random_state=seed)
        elif method == "missforest":
            imp = IterativeImputer(
                estimator=ExtraTreesRegressor(n_estimators=10, max_depth=10, random_state=seed, n_jobs=4),
                max_iter=5,
                n_nearest_features=n_near,
                min_value=-5.0,
                max_value=5.0,
                random_state=seed,
            )
        else:
            raise ValueError(method)
        tr_imp_s = imp.fit_transform(tr_s)
        te_imp_s = imp.transform(te_s)
    imp_ms = (time.perf_counter() - t0) * 1000.0

    # Replace ONLY missing entries, restoring original scale
    tr_imp = np.where(np.isfinite(tr_v), tr_v, tr_imp_s * sd + mu).astype(np.float32)
    te_imp = np.where(np.isfinite(te_v), te_v, te_imp_s * sd + mu).astype(np.float32)

    tr_num[:, valid_c] = tr_imp
    te_num[:, valid_c] = te_imp

    if is_df:
        X_tr_out = X_tr.copy()
        X_te_out = X_te.copy()
        for j, c in enumerate(num_cols):
            X_tr_out[c] = tr_num[:, j]
            X_te_out[c] = te_num[:, j]
        return X_tr_out, X_te_out, imp_ms
    return tr_num, te_num, imp_ms


def _paired_p(per_m: list[dict], per_b: list[dict]) -> str:
    dm = {p["name"]: p["nrmse"] for p in per_m}
    db = {p["name"]: p["nrmse"] for p in per_b}
    common = sorted(set(dm) & set(db))
    diffs = np.array([dm[k] - db[k] for k in common], dtype=np.float64)
    if len(common) < 6 or np.allclose(diffs, 0.0):
        return "—"
    _, p = wilcoxon(diffs, zero_method="wilcox")
    return f"{p:.3f}" if p >= 0.001 else "<.001"


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42
    folds = 5
    regimes = ["mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]

    man = json.loads((RES_DIR / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
    items = load_pickle_compat(resolve_repo_path(man["reg_path"]))

    cfg_b0 = MissTabICLConfig(task="reg", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
    model_b0 = MissTabICL.from_official(cfg_b0, device=device)
    inf_b0 = MissTabICLInferencer(model_b0, n_estimators=4, device=device, seed=seed)

    methods = ["knn5", "mice", "missforest"]
    all_res = {}
    for meth in methods:
        print(f"\n=== Evaluating {meth.upper()} + Official TabICLv2 (B0) on 11 REG datasets ===", flush=True)
        meth_res = {}
        for reg in regimes:
            per = []
            imp_times = []
            for idx_ds, it in enumerate(items):
                X_m, _ = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
                kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
                nrmses = []
                for tr_idx, te_idx in kf.split(np.zeros(len(it.y))):
                    X_tr_raw, X_te_raw = _pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx)
                    X_tr_i, X_te_i, imp_ms = _impute_fold_numeric(X_tr_raw, X_te_raw, meth, seed)
                    imp_times.append(imp_ms)
                    pred = inf_b0.predict(X_tr_i, it.y[tr_idx], X_te_i)
                    rmse = float(np.sqrt(np.mean((pred - it.y[te_idx]) ** 2)))
                    sd = float(np.std(it.y[te_idx])) + 1e-12
                    nrmses.append(rmse / sd)
                per.append({"name": it.name, "nrmse": float(np.mean(nrmses))})
            meth_res[reg] = {
                "mean_nrmse": float(np.mean([p["nrmse"] for p in per])),
                "mean_impute_ms": float(np.mean(imp_times)),
                "per_dataset": per,
            }
            print(
                f"  [{meth:10s}+B0] {reg:20s} nRMSE={meth_res[reg]['mean_nrmse']:.4f} "
                f"(avg impute={meth_res[reg]['mean_impute_ms']:.1f} ms/fold)",
                flush=True,
            )
        all_res[f"{meth}_b0"] = meth_res

    # Load B0, M1, M4 for unified summary table
    b0 = json.loads((RES_DIR / "eval_official_reg_full.json").read_text(encoding="utf-8"))["results"]
    m1 = json.loads((RES_DIR / "runs" / "m1_reg" / "eval_step-05000_full.json").read_text(encoding="utf-8"))["results"]
    m4 = json.loads((RES_DIR / "runs" / "m4_reg" / "eval_step-05000_full.json").read_text(encoding="utf-8"))["results"]

    lines = [
        "### End-to-End 'Impute-then-Predict' vs OmniTabICL (11 TabArena Regression Datasets, nRMSE ↓)\n",
        "| Method | MCAR 30% | Block 30% | MNAR Censor | MNAR Inform. | Avg Missing Δ vs B0 | Extra Impute Overhead (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [
        ("Official TabICLv2 (B0, Mean-Imp)", b0, None),
        ("KNNImputer (k=5) + Official B0", all_res["knn5_b0"], "knn5_b0"),
        ("IterativeImputer (MICE) + Official B0", all_res["mice_b0"], "mice_b0"),
        ("MissForest (ExtraTrees) + Official B0", all_res["missforest_b0"], "missforest_b0"),
        ("OmniTabICL M1 (End-to-End, 1-Pass)", m1, None),
        ("OmniTabICL M4 (+Fourier, 1-Pass)", m4, None),
    ]
    for lbl, res, key in rows:
        cells = []
        deltas = []
        for r in regimes:
            v = res[r]["mean_nrmse"]
            if lbl.startswith("Official TabICLv2"):
                cells.append(f"{v:.4f}")
            else:
                d = v - b0[r]["mean_nrmse"]
                deltas.append(d)
                p_str = _paired_p(res[r]["per_dataset"], b0[r]["per_dataset"])
                cells.append(f"{v:.4f} ({d:+.4f}, p={p_str})")
        avg_d = f"{float(np.mean(deltas)):+.4f}" if deltas else "—"
        imp_ms = f"{float(np.mean([res[r]['mean_impute_ms'] for r in regimes])):.1f}" if key else "0.0"
        lines.append(f"| {lbl} | " + " | ".join(cells) + f" | {avg_d} | {imp_ms} |")

    md_text = "\n".join(lines) + "\n"
    out_json = RES_DIR / "eval_impute_then_predict_reg.json"
    out_md = RES_DIR / "summary_impute_then_predict_reg.md"
    out_json.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
