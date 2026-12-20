"""Evaluate XGBoost (native NaN split learning) on the full 36-dataset TabArena benchmark suite.

Outputs:
  - results/full_baseline_probe_clf.json (25 classification datasets x 5 missingness regimes)
  - results/full_baseline_probe_reg.json (11 regression datasets x 5 missingness regimes)

Consumed automatically by `compare_results.py --suite full`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness, prep_for_xgb  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def eval_xgb_clf(items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        for idx_ds, it in enumerate(items):
            X_m, _ = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            aucs, baccs = [], []
            n_c = int(len(np.unique(it.y)))
            for tr_idx, te_idx in skf.split(np.zeros(len(it.y)), it.y):
                X_tr, X_te = prep_for_xgb(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                y_tr, y_te = it.y[tr_idx], it.y[te_idx]
                model = xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss" if n_c == 2 else "mlogloss",
                    random_state=seed,
                    n_jobs=4,
                    tree_method="hist",
                )
                model.fit(X_tr, y_tr)
                proba = model.predict_proba(X_te)[:, :n_c]
                if n_c == 2:
                    aucs.append(roc_auc_score(y_te, proba[:, 1]))
                else:
                    aucs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
                baccs.append(balanced_accuracy_score(y_te, proba.argmax(1)))
            per.append({"name": it.name, "auc": float(np.nanmean(aucs)), "bacc": float(np.mean(baccs))})
        out[reg] = {
            "mean_auc": float(np.nanmean([p["auc"] for p in per])),
            "mean_bacc": float(np.nanmean([p["bacc"] for p in per])),
            "per_dataset": per,
        }
        print(f"  [xgb clf] {reg:20s} AUC={out[reg]['mean_auc']:.4f} bACC={out[reg]['mean_bacc']:.4f}", flush=True)
    return out


def eval_xgb_reg(items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        for idx_ds, it in enumerate(items):
            X_m, _ = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
            kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
            nrmses = []
            for tr_idx, te_idx in kf.split(np.zeros(len(it.y))):
                X_tr, X_te = prep_for_xgb(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                y_tr, y_te = it.y[tr_idx], it.y[te_idx]
                model = xgb.XGBRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    n_jobs=4,
                    tree_method="hist",
                )
                model.fit(X_tr, y_tr)
                pred = model.predict(X_te)
                rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
                sd = float(np.std(y_te)) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": it.name, "nrmse": float(np.mean(nrmses))})
        out[reg] = {
            "mean_nrmse": float(np.nanmean([p["nrmse"] for p in per])),
            "per_dataset": per,
        }
        print(f"  [xgb reg] {reg:20s} nRMSE={out[reg]['mean_nrmse']:.4f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["clf", "reg", "all"], default="all")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    man = json.loads((RES_DIR / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]

    if args.task in ("clf", "all"):
        clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
        print(f"=== XGBoost Full-Suite CLF ({len(clf_items)} datasets) ===", flush=True)
        res = {"xgboost": eval_xgb_clf(clf_items, regimes, folds=args.folds, seed=args.seed)}
        out_p = RES_DIR / "full_baseline_probe_clf.json"
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved -> {out_p}", flush=True)

    if args.task in ("reg", "all"):
        reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
        print(f"=== XGBoost Full-Suite REG ({len(reg_items)} datasets) ===", flush=True)
        res = {"xgboost": eval_xgb_reg(reg_items, regimes, folds=args.folds, seed=args.seed)}
        out_p = RES_DIR / "full_baseline_probe_reg.json"
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved -> {out_p}", flush=True)

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
