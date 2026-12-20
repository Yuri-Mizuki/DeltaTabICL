"""Evaluate Official TabICLv2 (B0) + Missingness Indicator Augmentation (B0 + MissInd).

Appends binary missingness indicator columns (fit strictly on each fold's training split,
matching sklearn's MissingIndicator(features='missing-only')) to the input table before
feeding into frozen Official TabICLv2 (4 estimators, strict FP32).

Uses the exact same datasets, folds, and missingness seeds as `eval_miss.py --suite full`.
Outputs:
  - results/eval_official_missind_reg_full.json
  - results/eval_official_missind_clf_full.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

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


def append_missing_indicators(X_tr, X_te):
    """Leak-free missingness indicator augmentation fit on X_tr."""
    if isinstance(X_tr, pd.DataFrame):
        na_tr = X_tr.isna()
        cols_with_na = [c for c in X_tr.columns if bool(na_tr[c].any())]
        if not cols_with_na:
            return X_tr, X_te
        ind_tr = pd.DataFrame(
            {f"__isna_{i}": na_tr[c].astype(np.float32).values for i, c in enumerate(cols_with_na)},
            index=X_tr.index,
        )
        na_te = X_te.isna()
        ind_te = pd.DataFrame(
            {f"__isna_{i}": na_te[c].astype(np.float32).values for i, c in enumerate(cols_with_na)},
            index=X_te.index,
        )
        return pd.concat([X_tr, ind_tr], axis=1), pd.concat([X_te, ind_te], axis=1)
    else:
        arr_tr = np.asarray(X_tr)
        arr_te = np.asarray(X_te)
        na_tr = pd.isna(arr_tr)
        cols_with_na = np.where(na_tr.any(axis=0))[0]
        if len(cols_with_na) == 0:
            return X_tr, X_te
        ind_tr = na_tr[:, cols_with_na].astype(np.float32)
        ind_te = pd.isna(arr_te)[:, cols_with_na].astype(np.float32)
        return np.hstack([arr_tr, ind_tr]), np.hstack([arr_te, ind_te])


def eval_reg_missind(inferencer: MissTabICLInferencer, items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        t_reg = time.perf_counter()
        for idx_ds, it in enumerate(items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m, _ = inject_missingness(X_raw, y_raw, reg, seed=seed + idx_ds * 17)
            kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
            nrmses = []
            for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                X_tr, X_te = append_missing_indicators(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                pred = inferencer.predict(X_tr, y_raw[tr_idx], X_te)
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        out[reg] = {
            "mean_nrmse": float(np.nanmean([p["nrmse"] for p in per])),
            "elapsed_s": round(time.perf_counter() - t_reg, 2),
            "per_dataset": per,
        }
        print(f"  [B0+MissInd reg] {reg:20s} nRMSE={out[reg]['mean_nrmse']:.4f} ({out[reg]['elapsed_s']:.1f}s)", flush=True)
    return out


def eval_clf_missind(inferencer: MissTabICLInferencer, items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        t_reg = time.perf_counter()
        for idx_ds, it in enumerate(items):
            X_m, _ = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            aucs, baccs = [], []
            for tr_idx, te_idx in skf.split(np.zeros(len(it.y)), it.y):
                X_tr, X_te = append_missing_indicators(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                y_tr, y_te = it.y[tr_idx], it.y[te_idx]
                proba = inferencer.predict_proba(X_tr, y_tr, X_te)
                n_c = len(np.unique(y_te))
                proba = proba[:, :n_c]
                if n_c == 2:
                    aucs.append(roc_auc_score(y_te, proba[:, 1]))
                else:
                    aucs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
                baccs.append(balanced_accuracy_score(y_te, proba.argmax(1)))
            per.append({"name": it.name, "auc": float(np.nanmean(aucs)), "bacc": float(np.mean(baccs))})
        out[reg] = {
            "mean_auc": float(np.nanmean([p["auc"] for p in per])),
            "mean_bacc": float(np.nanmean([p["bacc"] for p in per])),
            "elapsed_s": round(time.perf_counter() - t_reg, 2),
            "per_dataset": per,
        }
        print(f"  [B0+MissInd clf] {reg:20s} AUC={out[reg]['mean_auc']:.4f} ({out[reg]['elapsed_s']:.1f}s)", flush=True)
    return out


def print_comparison(task: str, res_mi: dict):
    b0_path = RES_DIR / f"eval_official_{task}_full.json"
    b0 = json.loads(b0_path.read_text(encoding="utf-8"))["results"]
    metric = "nrmse" if task == "reg" else "auc"
    mkey = f"mean_{metric}"
    print(f"\n=== Summary: B0+MissInd vs Official B0 ({task}) ===")
    for reg in ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]:
        a = {p["name"]: p[metric] for p in b0[reg]["per_dataset"]}
        b = {p["name"]: p[metric] for p in res_mi[reg]["per_dataset"]}
        keys = sorted(a.keys())
        diffs = [b[k] - a[k] for k in keys]
        if all(abs(d) < 1e-12 for d in diffs):
            p = 1.0
        else:
            _, p = wilcoxon(diffs)
        print(f"  {reg:20s}: B0={b0[reg][mkey]:.4f} -> B0+MissInd={res_mi[reg][mkey]:.4f} (delta={np.mean(diffs):+.4f}, p={p:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["reg", "clf", "all"], default="all")
    ap.add_argument("--n_estimators", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    man = json.loads((RES_DIR / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]

    for task in (["reg", "clf"] if args.task == "all" else [args.task]):
        print(f"\n=== Evaluating Official TabICLv2 + Missing Indicator ({task.upper()}) ===", flush=True)
        cfg = MissTabICLConfig(task=task, use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
        model = MissTabICL.from_official(cfg, device=args.device)
        inferencer = MissTabICLInferencer(model, n_estimators=args.n_estimators, device=args.device, seed=args.seed)
        suite_path = resolve_repo_path(man["reg_path"] if task == "reg" else man["clf_path"])
        items = load_pickle_compat(suite_path)
        res = (
            eval_reg_missind(inferencer, items, regimes, folds=args.folds, seed=args.seed)
            if task == "reg"
            else eval_clf_missind(inferencer, items, regimes, folds=args.folds, seed=args.seed)
        )
        out_path = RES_DIR / f"eval_official_missind_{task}_full.json"
        out_path.write_text(json.dumps({"tag": f"official_missind_{task}", "task": task, "suite": "full", "results": res}, indent=2), encoding="utf-8")
        print_comparison(task, res)
        print(f"Saved -> {out_path}", flush=True)

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
