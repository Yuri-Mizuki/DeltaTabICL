"""Step 1 Baseline Probe: Measure how official TabICLv2 degrades under realistic missingness.

Compares on locally cached TabArena classification (9 datasets) & OpenML regression (4 datasets):
  1. Official TabICLv2 (uses blind SimpleImputer on numeric cols; no NaN indicator)
  2. TabICLv2 + Naive MissingIndicator (appends binary isna columns — tests quick-fix ceiling)
  3. XGBoost (native missing-value split learning baseline)

Missingness regimes (aligned with NVIDIA Kumo sdm/prior/tabular/transform/missing):
  - clean:           0% added missingness
  - mcar_30:         30% independent random missingness (MCAR)
  - block_30:        ~30% block missingness (half of cols missing together on 60% of rows)
  - mnar_censor_30:  ~30% right/left-tail censoring on numeric values (MNAR, informative)
  - mnar_latent_30:  ~30% target/latent-correlated informative missingness (like medical tests)

Usage:
    D:/miniconda3/envs/tabmod/python.exe probe_missingness.py
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lite"))

from tabicl import TabICLClassifier, TabICLRegressor  # noqa: E402

CACHE_DIR = ROOT / "lite" / "results" / "data_cache"
OUT_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# Missingness injectors (deterministic given seed; applied to full X before split
# for data-generating-process realism, without leaking test labels at fit/predict)
# ---------------------------------------------------------------------------

def _to_float_view(X) -> tuple[np.ndarray, list[int]]:
    """Return numeric-column indices and a float array view for quantile/censoring logic."""
    if isinstance(X, pd.DataFrame):
        num_idx = [i for i, dt in enumerate(X.dtypes) if pd.api.types.is_numeric_dtype(dt)]
        arr = np.full(X.shape, np.nan, dtype=np.float64)
        for i in num_idx:
            arr[:, i] = pd.to_numeric(X.iloc[:, i], errors="coerce").to_numpy(dtype=np.float64)
        return arr, num_idx
    arr = np.asarray(X, dtype=np.float64)
    return arr, list(range(arr.shape[1]))


def _apply_mask(X, mask: np.ndarray):
    """Apply boolean mask (True -> NaN) preserving DataFrame dtypes (cast int->float if needed)."""
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        for j, col in enumerate(df.columns):
            col_mask = mask[:, j]
            if not col_mask.any():
                continue
            if pd.api.types.is_integer_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                df[col] = df[col].astype("float64")
            elif isinstance(df[col].dtype, pd.CategoricalDtype):
                df[col] = df[col].astype("object")
            df.iloc[col_mask, j] = np.nan
        return df
    arr = np.asarray(X, dtype=np.float32).copy()
    arr[mask] = np.nan
    return arr


def inject_missingness(X, y: np.ndarray, regime: str, seed: int = 42):
    """Inject realistic missingness into X according to `regime`."""
    n_rows, n_cols = X.shape
    if regime == "clean":
        return X, 0.0

    rng = np.random.default_rng(seed)
    mask = np.zeros((n_rows, n_cols), dtype=bool)

    if regime == "mcar_30":
        mask = rng.random((n_rows, n_cols)) < 0.30

    elif regime == "block_30":
        # Mask ~50% of columns simultaneously on ~60% of rows -> ~30% overall
        n_mcols = max(1, int(round(n_cols * 0.50)))
        n_mrows = max(1, int(round(n_rows * 0.60)))
        cols = rng.choice(n_cols, size=n_mcols, replace=False)
        rows = rng.choice(n_rows, size=n_mrows, replace=False)
        mask[np.ix_(rows, cols)] = True

    elif regime == "mnar_censor_30":
        # Censor top/bottom 30% values on numeric columns; random 30% on categorical columns
        arr, num_idx = _to_float_view(X)
        num_set = set(num_idx)
        for j in range(n_cols):
            if j in num_set:
                vals = arr[:, j]
                valid = np.isfinite(vals)
                if valid.sum() < 10:
                    continue
                if j % 2 == 0:
                    thr = np.nanquantile(vals[valid], 0.70)
                    cand = valid & (vals >= thr)
                else:
                    thr = np.nanquantile(vals[valid], 0.30)
                    cand = valid & (vals <= thr)
                # Keep probabilistic edge (85% masked in tail + 5% outside) for realism
                p = np.where(cand, 0.85, 0.05)
                mask[:, j] = rng.random(n_rows) < p
            else:
                mask[:, j] = rng.random(n_rows) < 0.30

    elif regime == "mnar_informative_30":
        # Informative missingness driven by underlying target/latent state (like Kumo MaskByTarget):
        # High-y (or selected class) rows have much higher missing rate in half the columns.
        y_arr = np.asarray(y, dtype=np.float64)
        uniq = np.unique(y_arr)
        if len(uniq) <= 10:
            high_group = (y_arr == uniq[-1])
        else:
            high_group = y_arr >= np.median(y_arr)
        n_mcols = max(1, n_cols // 2)
        cols = rng.choice(n_cols, size=n_mcols, replace=False)
        for j in cols:
            p = np.where(high_group, 0.55, 0.10)
            mask[:, j] = rng.random(n_rows) < p
        # Add mild 10% MCAR on remaining cols
        other_cols = [j for j in range(n_cols) if j not in set(cols)]
        if other_cols:
            mask[:, other_cols] = rng.random((n_rows, len(other_cols))) < 0.10
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Safety: never allow an entire row or entire column to be 100% NaN
    for j in range(n_cols):
        if mask[:, j].all():
            mask[rng.integers(0, n_rows), j] = False
    for i in range(n_rows):
        if mask[i, :].all():
            mask[i, rng.integers(0, n_cols)] = False

    X_masked = _apply_mask(X, mask)
    actual_rate = float(mask.mean())
    return X_masked, actual_rate


def add_missing_indicators(X_tr, X_te):
    """Append binary isna indicator columns for columns that have missingness in train or test."""
    if isinstance(X_tr, pd.DataFrame):
        tr_na = X_tr.isna().astype(np.float32)
        te_na = X_te.isna().astype(np.float32)
        cols = [c for c in X_tr.columns if tr_na[c].any() or te_na[c].any()]
        if not cols:
            return X_tr, X_te
        tr_ind = tr_na[cols].rename(columns={c: f"__na_{c}" for c in cols})
        te_ind = te_na[cols].rename(columns={c: f"__na_{c}" for c in cols})
        return (
            pd.concat([X_tr.reset_index(drop=True), tr_ind.reset_index(drop=True)], axis=1),
            pd.concat([X_te.reset_index(drop=True), te_ind.reset_index(drop=True)], axis=1),
        )
    tr_na = np.isnan(X_tr).astype(np.float32)
    te_na = np.isnan(X_te).astype(np.float32)
    cols = np.where((tr_na.sum(0) + te_na.sum(0)) > 0)[0]
    if len(cols) == 0:
        return X_tr, X_te
    return np.hstack([X_tr, tr_na[:, cols]]), np.hstack([X_te, te_na[:, cols]])


def prep_for_xgb(X_tr, X_te):
    """Convert DataFrame to float32 preserving NaN (categories -> ordinal, NaN stays NaN)."""
    if not isinstance(X_tr, pd.DataFrame):
        return np.asarray(X_tr, dtype=np.float32), np.asarray(X_te, dtype=np.float32)
    tr_cols, te_cols = [], []
    for c in X_tr.columns:
        if pd.api.types.is_numeric_dtype(X_tr[c]):
            tr_cols.append(pd.to_numeric(X_tr[c], errors="coerce").to_numpy(dtype=np.float32)[:, None])
            te_cols.append(pd.to_numeric(X_te[c], errors="coerce").to_numpy(dtype=np.float32)[:, None])
        else:
            enc = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                encoded_missing_value=np.nan,
            )
            tr_v = enc.fit_transform(X_tr[[c]].astype("object")).astype(np.float32)
            te_v = enc.transform(X_te[[c]].astype("object")).astype(np.float32)
            tr_cols.append(tr_v)
            te_cols.append(te_v)
    return np.hstack(tr_cols), np.hstack(te_cols)


def _pos_idx(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


# ---------------------------------------------------------------------------
# Evaluation loops
# ---------------------------------------------------------------------------

def eval_clf_suite(items, regime: str, method: str, folds: int = 5, n_estimators: int = 4, seed: int = 42):
    per = []
    for idx_ds, it in enumerate(items):
        X_m, rate = inject_missingness(it.X, it.y, regime, seed=seed + idx_ds * 17)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        aucs, baccs = [], []
        for tr_idx, te_idx in skf.split(np.zeros(len(it.y)), it.y):
            X_tr, X_te = _pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx)
            y_tr, y_te = it.y[tr_idx], it.y[te_idx]
            try:
                if method == "tabicl":
                    clf = TabICLClassifier(
                        allow_auto_download=False, n_estimators=n_estimators, device="cuda", random_state=seed
                    )
                    clf.fit(X_tr, y_tr)
                    proba = clf.predict_proba(X_te)
                elif method == "tabicl_na_ind":
                    X_tr_i, X_te_i = add_missing_indicators(X_tr, X_te)
                    clf = TabICLClassifier(
                        allow_auto_download=False, n_estimators=n_estimators, device="cuda", random_state=seed
                    )
                    clf.fit(X_tr_i, y_tr)
                    proba = clf.predict_proba(X_te_i)
                elif method == "xgboost":
                    X_tr_x, X_te_x = prep_for_xgb(X_tr, X_te)
                    n_c = int(len(np.unique(it.y)))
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
                    model.fit(X_tr_x, y_tr)
                    proba = model.predict_proba(X_te_x)
                else:
                    raise ValueError(method)
            except Exception as e:
                warnings.warn(f"[{method}/{regime}] {it.name} fold failed: {e}")
                continue

            n_c = len(np.unique(y_te))
            proba = proba[:, :n_c]
            if n_c == 2:
                aucs.append(roc_auc_score(y_te, proba[:, 1]))
            else:
                aucs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
            baccs.append(balanced_accuracy_score(y_te, proba.argmax(1)))

        per.append({
            "name": it.name,
            "auc": float(np.nanmean(aucs)),
            "bacc": float(np.mean(baccs)),
            "miss_rate": rate,
        })
    return {
        "mean_auc": float(np.nanmean([p["auc"] for p in per])),
        "mean_bacc": float(np.nanmean([p["bacc"] for p in per])),
        "per_dataset": per,
    }


def eval_reg_suite(items, regime: str, method: str, folds: int = 5, n_estimators: int = 4, seed: int = 42):
    per = []
    for idx_ds, it in enumerate(items):
        X_m, rate = inject_missingness(it["X"], it["y"], regime, seed=seed + idx_ds * 17)
        kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
        nrmses = []
        for tr_idx, te_idx in kf.split(X_m):
            X_tr, X_te = X_m[tr_idx], X_m[te_idx]
            y_tr, y_te = it["y"][tr_idx], it["y"][te_idx]
            try:
                if method == "tabicl":
                    reg = TabICLRegressor(
                        allow_auto_download=False, n_estimators=n_estimators, device="cuda", random_state=seed
                    )
                    reg.fit(X_tr, y_tr)
                    pred = reg.predict(X_te)
                elif method == "tabicl_na_ind":
                    X_tr_i, X_te_i = add_missing_indicators(X_tr, X_te)
                    reg = TabICLRegressor(
                        allow_auto_download=False, n_estimators=n_estimators, device="cuda", random_state=seed
                    )
                    reg.fit(X_tr_i, y_tr)
                    pred = reg.predict(X_te_i)
                elif method == "xgboost":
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
                else:
                    raise ValueError(method)
            except Exception as e:
                warnings.warn(f"[{method}/{regime}] {it['name']} fold failed: {e}")
                continue
            rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
            sd = float(np.std(y_te)) + 1e-12
            nrmses.append(rmse / sd)

        per.append({"name": it["name"], "nrmse": float(np.mean(nrmses)), "miss_rate": rate})
    return {
        "mean_nrmse": float(np.nanmean([p["nrmse"] for p in per])),
        "per_dataset": per,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CACHE_DIR / "frames_clf_rows1000_seed42.pkl", "rb") as f:
        clf_items = pickle.load(f)

    z = np.load(CACHE_DIR / "reg_rows1000_seed42.npz", allow_pickle=True)
    reg_items = [
        {"name": str(n), "X": np.asarray(x, dtype=np.float32), "y": np.asarray(y, dtype=np.float32)}
        for n, x, y in zip(z["names"], z["X"], z["y"])
    ]

    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]
    methods = ["tabicl", "tabicl_na_ind", "xgboost"]

    results = {"clf": {}, "reg": {}}

    print("=== Classification Probe (9 TabArena datasets, 5-fold CV, ROC-AUC higher=better) ===")
    for reg_name in regimes:
        results["clf"][reg_name] = {}
        row_str = f"{reg_name:20s} |"
        for m in methods:
            if reg_name == "clean" and m == "tabicl_na_ind":
                results["clf"][reg_name][m] = results["clf"][reg_name]["tabicl"]
            else:
                results["clf"][reg_name][m] = eval_clf_suite(clf_items, reg_name, m)
            auc = results["clf"][reg_name][m]["mean_auc"]
            row_str += f" {m}={auc:.4f} |"
        print(row_str, flush=True)

    print("\n=== Regression Probe (4 OpenML datasets, 5-fold CV, nRMSE lower=better) ===")
    for reg_name in regimes:
        results["reg"][reg_name] = {}
        row_str = f"{reg_name:20s} |"
        for m in methods:
            if reg_name == "clean" and m == "tabicl_na_ind":
                results["reg"][reg_name][m] = results["reg"][reg_name]["tabicl"]
            else:
                results["reg"][reg_name][m] = eval_reg_suite(reg_items, reg_name, m)
            nrmse = results["reg"][reg_name][m]["mean_nrmse"]
            row_str += f" {m}={nrmse:.4f} |"
        print(row_str, flush=True)

    out_path = OUT_DIR / "missingness_baseline_probe.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
