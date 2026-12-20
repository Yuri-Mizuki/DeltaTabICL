"""Evaluate Tuned LightGBM and Tuned XGBoost (native NaN handling, leak-free per-fold HPO)
on the full 36-dataset TabArena benchmark suite (11 regression + 25 classification).

For each outer CV fold, performs leak-free hyperparameter tuning over 12 diverse configs
using an inner 80/20 validation split with early stopping (up to 1000 trees, patience 30),
then refits the best configuration on the full outer training split at `best_iteration`.

Outputs:
  - results/eval_gbdt_tuned_reg_full.json
  - results/eval_gbdt_tuned_clf_full.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness, prep_for_xgb  # noqa: E402

RES_DIR = REPO_ROOT / "results"

LGBM_GRID = [
    dict(learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.03, num_leaves=63, max_depth=8, min_child_samples=10, subsample=0.9, colsample_bytree=0.7, reg_lambda=5.0),
    dict(learning_rate=0.05, num_leaves=15, max_depth=4, min_child_samples=5, subsample=0.8, colsample_bytree=1.0, reg_lambda=0.0),
    dict(learning_rate=0.05, num_leaves=31, max_depth=6, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=20, subsample=0.9, colsample_bytree=0.7, reg_lambda=2.0),
    dict(learning_rate=0.05, num_leaves=63, max_depth=8, min_child_samples=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.08, num_leaves=15, max_depth=5, min_child_samples=15, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0),
    dict(learning_rate=0.08, num_leaves=31, max_depth=6, min_child_samples=10, subsample=1.0, colsample_bytree=0.7, reg_lambda=1.0),
    dict(learning_rate=0.10, num_leaves=15, max_depth=4, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0),
    dict(learning_rate=0.10, num_leaves=31, max_depth=6, min_child_samples=20, subsample=0.8, colsample_bytree=1.0, reg_lambda=5.0),
    dict(learning_rate=0.02, num_leaves=31, max_depth=6, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
]

XGB_GRID = [
    dict(learning_rate=0.03, max_depth=4, min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.03, max_depth=6, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.03, max_depth=8, min_child_weight=5, subsample=0.9, colsample_bytree=0.7, reg_lambda=5.0),
    dict(learning_rate=0.05, max_depth=4, min_child_weight=1, subsample=0.8, colsample_bytree=1.0, reg_lambda=0.5),
    dict(learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.05, max_depth=6, min_child_weight=5, subsample=0.9, colsample_bytree=0.7, reg_lambda=3.0),
    dict(learning_rate=0.05, max_depth=8, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0),
    dict(learning_rate=0.08, max_depth=4, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0),
    dict(learning_rate=0.08, max_depth=6, min_child_weight=1, subsample=1.0, colsample_bytree=0.7, reg_lambda=1.0),
    dict(learning_rate=0.10, max_depth=3, min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.10, max_depth=5, min_child_weight=3, subsample=0.8, colsample_bytree=1.0, reg_lambda=5.0),
    dict(learning_rate=0.02, max_depth=6, min_child_weight=2, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
]


def _fit_predict_tuned(algo: str, task: str, X_tr, y_tr, X_te, n_c: int, seed: int):
    # Inner 80/20 split for leak-free HPO + early stopping
    if task == "clf":
        # Guard against tiny minority classes in inner split
        _, counts = np.unique(y_tr, return_counts=True)
        strat = y_tr if counts.min() >= 2 else None
        X_in_tr, X_in_va, y_in_tr, y_in_va = train_test_split(
            X_tr, y_tr, test_size=0.2, random_state=seed, stratify=strat
        )
    else:
        X_in_tr, X_in_va, y_in_tr, y_in_va = train_test_split(
            X_tr, y_tr, test_size=0.2, random_state=seed
        )

    best_score = float("inf")
    best_cfg = None
    best_iters = 200

    if algo == "lightgbm_tuned":
        import lightgbm as lgb

        for cfg in LGBM_GRID:
            params = dict(
                n_estimators=1000,
                subsample_freq=1,
                random_state=seed,
                n_jobs=4,
                verbose=-1,
                **cfg,
            )
            model = lgb.LGBMClassifier(**params) if task == "clf" else lgb.LGBMRegressor(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(
                    X_in_tr,
                    y_in_tr,
                    eval_set=[(X_in_va, y_in_va)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                bi = int(getattr(model, "best_iteration_", 0) or 200)
                if task == "clf":
                    p_va = np.clip(np.asarray(model.predict_proba(X_in_va), dtype=np.float64)[:, :n_c], 1e-7, 1 - 1e-7)
                    score = float(log_loss(y_in_va, p_va, labels=list(range(n_c))))
                else:
                    pred_va = np.asarray(model.predict(X_in_va), dtype=np.float64).reshape(-1)
                    score = float(np.sqrt(np.mean((pred_va - y_in_va) ** 2)))
            if score < best_score:
                best_score = score
                best_cfg = cfg
                best_iters = max(20, bi)

        # Refit on full outer training fold
        final_params = dict(
            n_estimators=best_iters,
            subsample_freq=1,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
            **best_cfg,
        )
        final_model = lgb.LGBMClassifier(**final_params) if task == "clf" else lgb.LGBMRegressor(**final_params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(X_tr, y_tr)
            if task == "clf":
                return np.asarray(final_model.predict_proba(X_te), dtype=np.float64)[:, :n_c]
            return np.asarray(final_model.predict(X_te), dtype=np.float64).reshape(-1)

    elif algo == "xgboost_tuned":
        import xgboost as xgb

        for cfg in XGB_GRID:
            params = dict(
                n_estimators=1000,
                tree_method="hist",
                early_stopping_rounds=30,
                random_state=seed,
                n_jobs=4,
                verbosity=0,
                **cfg,
            )
            if task == "clf":
                params["eval_metric"] = "logloss" if n_c == 2 else "mlogloss"
                model = xgb.XGBClassifier(**params)
            else:
                params["eval_metric"] = "rmse"
                model = xgb.XGBRegressor(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_in_tr, y_in_tr, eval_set=[(X_in_va, y_in_va)], verbose=False)
                bi = int(getattr(model, "best_iteration", 199)) + 1
                if task == "clf":
                    p_va = np.clip(np.asarray(model.predict_proba(X_in_va), dtype=np.float64)[:, :n_c], 1e-7, 1 - 1e-7)
                    score = float(log_loss(y_in_va, p_va, labels=list(range(n_c))))
                else:
                    pred_va = np.asarray(model.predict(X_in_va), dtype=np.float64).reshape(-1)
                    score = float(np.sqrt(np.mean((pred_va - y_in_va) ** 2)))
            if score < best_score:
                best_score = score
                best_cfg = cfg
                best_iters = max(20, bi)

        final_params = dict(
            n_estimators=best_iters,
            tree_method="hist",
            random_state=seed,
            n_jobs=4,
            verbosity=0,
            **best_cfg,
        )
        final_model = xgb.XGBClassifier(**final_params) if task == "clf" else xgb.XGBRegressor(**final_params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(X_tr, y_tr)
            if task == "clf":
                return np.asarray(final_model.predict_proba(X_te), dtype=np.float64)[:, :n_c]
            return np.asarray(final_model.predict(X_te), dtype=np.float64).reshape(-1)

    raise ValueError(f"Unknown algo: {algo}")


def eval_tuned_reg(algo: str, items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        t_r = time.perf_counter()
        for idx_ds, it in enumerate(items):
            X_m, _ = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
            kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
            nrmses = []
            for f_i, (tr_idx, te_idx) in enumerate(kf.split(np.zeros(len(it.y)))):
                X_tr, X_te = prep_for_xgb(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                y_tr, y_te = it.y[tr_idx], it.y[te_idx]
                pred = _fit_predict_tuned(algo, "reg", X_tr, y_tr, X_te, 0, seed + f_i)
                rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
                sd = float(np.std(y_te)) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": it.name, "nrmse": float(np.mean(nrmses))})
        out[reg] = {
            "mean_nrmse": float(np.nanmean([p["nrmse"] for p in per])),
            "elapsed_s": round(time.perf_counter() - t_r, 2),
            "per_dataset": per,
        }
        print(f"  [{algo:14s} reg] {reg:20s} nRMSE={out[reg]['mean_nrmse']:.4f} ({out[reg]['elapsed_s']:.1f}s)", flush=True)
    return out


def eval_tuned_clf(algo: str, items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        t_r = time.perf_counter()
        for idx_ds, it in enumerate(items):
            X_m, _ = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            aucs, baccs = [], []
            n_c = int(len(np.unique(it.y)))
            for f_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(it.y)), it.y)):
                X_tr, X_te = prep_for_xgb(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                y_tr, y_te = it.y[tr_idx], it.y[te_idx]
                proba = _fit_predict_tuned(algo, "clf", X_tr, y_tr, X_te, n_c, seed + f_i)
                if n_c == 2:
                    aucs.append(roc_auc_score(y_te, proba[:, 1]))
                else:
                    aucs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
                baccs.append(balanced_accuracy_score(y_te, proba.argmax(1)))
            per.append({"name": it.name, "auc": float(np.nanmean(aucs)), "bacc": float(np.mean(baccs))})
        out[reg] = {
            "mean_auc": float(np.nanmean([p["auc"] for p in per])),
            "mean_bacc": float(np.nanmean([p["bacc"] for p in per])),
            "elapsed_s": round(time.perf_counter() - t_r, 2),
            "per_dataset": per,
        }
        print(f"  [{algo:14s} clf] {reg:20s} AUC={out[reg]['mean_auc']:.4f} ({out[reg]['elapsed_s']:.1f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["reg", "clf", "all"], default="all")
    ap.add_argument("--algos", nargs="+", choices=["lightgbm_tuned", "xgboost_tuned"], default=["lightgbm_tuned", "xgboost_tuned"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    man = json.loads((RES_DIR / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]

    if args.task in ("reg", "all"):
        reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
        out_reg = {}
        for algo in args.algos:
            print(f"\n=== {algo.upper()} Full-Suite REG ({len(reg_items)} datasets) ===", flush=True)
            out_reg[algo] = eval_tuned_reg(algo, reg_items, regimes, folds=args.folds, seed=args.seed)
        out_p = RES_DIR / "eval_gbdt_tuned_reg_full.json"
        out_p.write_text(json.dumps(out_reg, indent=2), encoding="utf-8")
        print(f"Saved -> {out_p}", flush=True)

    if args.task in ("clf", "all"):
        clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
        out_clf = {}
        for algo in args.algos:
            print(f"\n=== {algo.upper()} Full-Suite CLF ({len(clf_items)} datasets) ===", flush=True)
            out_clf[algo] = eval_tuned_clf(algo, clf_items, regimes, folds=args.folds, seed=args.seed)
        out_p = RES_DIR / "eval_gbdt_tuned_clf_full.json"
        out_p.write_text(json.dumps(out_clf, indent=2), encoding="utf-8")
        print(f"Saved -> {out_p}", flush=True)

    print(f"\nTotal GBDT Tuned time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
