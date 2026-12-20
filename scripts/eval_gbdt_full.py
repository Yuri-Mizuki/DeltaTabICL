"""Evaluate LightGBM & CatBoost (native NaN handling) on the full 36-dataset TabArena benchmark suite.

Uses the exact same datasets, folds, missingness regimes/seeds, and feature preprocessing as
`eval_xgb_full.py`, and merges results into:
  - results/full_baseline_probe_clf.json (25 classification datasets x 5 missingness regimes)
  - results/full_baseline_probe_reg.json (11 regression datasets x 5 missingness regimes)

Consumed automatically by `compare_results.py --suite full`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness, prep_for_xgb  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def _make_model(algo: str, task: str, n_c: int, seed: int):
    if algo == "lightgbm":
        import lightgbm as lgb

        common = dict(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        if task == "clf":
            return lgb.LGBMClassifier(**common)
        return lgb.LGBMRegressor(**common)

    if algo == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        common = dict(
            iterations=200,
            depth=6,
            learning_rate=0.05,
            random_seed=seed,
            thread_count=4,
            verbose=0,
            allow_writing_files=False,
        )
        if task == "clf":
            loss = "Logloss" if n_c == 2 else "MultiClass"
            return CatBoostClassifier(loss_function=loss, **common)
        return CatBoostRegressor(loss_function="RMSE", **common)

    raise ValueError(f"Unknown algo: {algo}")


def eval_gbdt_clf(algo: str, items, regimes, folds: int = 5, seed: int = 42):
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
                model = _make_model(algo, "clf", n_c, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_tr, y_tr)
                    proba = np.asarray(model.predict_proba(X_te), dtype=np.float64)[:, :n_c]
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
        print(f"  [{algo:8s} clf] {reg:20s} AUC={out[reg]['mean_auc']:.4f} bACC={out[reg]['mean_bacc']:.4f}", flush=True)
    return out


def eval_gbdt_reg(algo: str, items, regimes, folds: int = 5, seed: int = 42):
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
                model = _make_model(algo, "reg", 0, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_tr, y_tr)
                    pred = np.asarray(model.predict(X_te), dtype=np.float64).reshape(-1)
                rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
                sd = float(np.std(y_te)) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": it.name, "nrmse": float(np.mean(nrmses))})
        out[reg] = {
            "mean_nrmse": float(np.nanmean([p["nrmse"] for p in per])),
            "per_dataset": per,
        }
        print(f"  [{algo:8s} reg] {reg:20s} nRMSE={out[reg]['mean_nrmse']:.4f}", flush=True)
    return out


def _merge_json(path: Path, updates: dict):
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing.update(updates)
    path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["clf", "reg", "all"], default="all")
    ap.add_argument("--algos", nargs="+", choices=["lightgbm", "catboost"], default=["lightgbm", "catboost"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    man = json.loads((RES_DIR / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]

    if args.task in ("clf", "all"):
        clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
        updates = {}
        for algo in args.algos:
            print(f"=== {algo.upper()} Full-Suite CLF ({len(clf_items)} datasets) ===", flush=True)
            updates[algo] = eval_gbdt_clf(algo, clf_items, regimes, folds=args.folds, seed=args.seed)
        out_p = RES_DIR / "full_baseline_probe_clf.json"
        _merge_json(out_p, updates)
        print(f"Merged -> {out_p}", flush=True)

    if args.task in ("reg", "all"):
        reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
        updates = {}
        for algo in args.algos:
            print(f"=== {algo.upper()} Full-Suite REG ({len(reg_items)} datasets) ===", flush=True)
            updates[algo] = eval_gbdt_reg(algo, reg_items, regimes, folds=args.folds, seed=args.seed)
        out_p = RES_DIR / "full_baseline_probe_reg.json"
        _merge_json(out_p, updates)
        print(f"Merged -> {out_p}", flush=True)

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
