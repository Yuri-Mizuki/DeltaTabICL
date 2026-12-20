"""Fair GBDT baselines on `asym_test_mcar_50` (Train Clean -> Test 50% MCAR):
  1. GBDT-Tuned + Train-Mean Imputation (standard production practice when train has no NaNs)
  2. GBDT-Tuned + Missingness Augmentation (duplicate train with 30-50% MCAR so trees learn NaN splits)

Compares directly against OmniTabICL M3/M4 and Official TabICLv2 (B0) from `eval_stress_probe.json`.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_asym_fair_gbdt.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_gbdt_tuned import _fit_predict_tuned  # noqa: E402
from eval_stress_probe import inject_stress, multiclass_brier, safe_wilcoxon  # noqa: E402
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx, prep_for_xgb  # noqa: E402


def apply_train_mean_impute(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill NaNs in X_tr and X_te using column means fitted strictly on X_tr."""
    X_tr_f = X_tr.copy()
    X_te_f = X_te.copy()
    col_means = np.nanmean(X_tr_f, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    tr_nan = np.isnan(X_tr_f)
    te_nan = np.isnan(X_te_f)
    if tr_nan.any():
        X_tr_f[tr_nan] = np.take(col_means, np.where(tr_nan)[1])
    if te_nan.any():
        X_te_f[te_nan] = np.take(col_means, np.where(te_nan)[1])
    return X_tr_f, X_te_f


def apply_miss_aug(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Augment clean X_tr with a 30-50% MCAR copy so GBDT learns native NaN split directions."""
    rng = np.random.default_rng(seed)
    X_aug = X_tr.copy()
    rates = rng.uniform(0.20, 0.60, size=(X_tr.shape[0], 1))
    mask = rng.random(X_tr.shape) < rates
    X_aug[mask] = np.nan
    return np.concatenate([X_tr, X_aug], axis=0), np.concatenate([y_tr, y_tr], axis=0)


def run_reg(reg_items, out_path: Path, res_all: dict):
    print("\n================ FAIR GBDT REGRESSION ON ASYM_TEST_MCAR_50 (11 TabArena) ================", flush=True)
    variants = [
        ("xgboost_meanimp", "xgboost_tuned", "meanimp"),
        ("lightgbm_meanimp", "lightgbm_tuned", "meanimp"),
        ("xgboost_missaug", "xgboost_tuned", "missaug"),
        ("lightgbm_missaug", "lightgbm_tuned", "missaug"),
    ]
    reg_out = {}
    for vname, algo, mode in variants:
        t0 = time.time()
        per = []
        for idx_ds, it in enumerate(reg_items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            nrmses = []
            for f_i, (tr_idx, te_idx) in enumerate(kf.split(np.zeros(len(y_raw)))):
                X_tr, X_te = prep_for_xgb(_pos_idx(X_raw, tr_idx), _pos_idx(X_m, te_idx))
                y_tr_fold = y_raw[tr_idx]
                if mode == "meanimp":
                    X_tr_use, X_te_use = apply_train_mean_impute(X_tr, X_te)
                    y_tr_use = y_tr_fold
                else:
                    X_tr_use, y_tr_use = apply_miss_aug(X_tr, y_tr_fold, seed=1000 + idx_ds * 31 + f_i)
                    X_te_use = X_te
                pred = _fit_predict_tuned(algo, "reg", X_tr_use, y_tr_use, X_te_use, 1, seed=42 + f_i)
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        reg_out[vname] = {
            "mean_nrmse": float(np.mean([p["nrmse"] for p in per])),
            "per_dataset": per,
        }
        print(f"[{vname:18s}] done in {time.time()-t0:5.1f}s | nRMSE={reg_out[vname]['mean_nrmse']:.4f}", flush=True)
        res_all["regression"] = reg_out
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")


def run_clf(clf_items, out_path: Path, res_all: dict):
    print("\n================ FAIR GBDT CLASSIFICATION ON ASYM_TEST_MCAR_50 (25 TabArena) ================", flush=True)
    variants = [
        ("xgboost_meanimp", "xgboost_tuned", "meanimp"),
        ("lightgbm_meanimp", "lightgbm_tuned", "meanimp"),
        ("xgboost_missaug", "xgboost_tuned", "missaug"),
        ("lightgbm_missaug", "lightgbm_tuned", "missaug"),
    ]
    clf_out = {}
    for vname, algo, mode in variants:
        t0 = time.time()
        per = []
        for idx_ds, it in enumerate(clf_items):
            X_raw, y_raw = it.X, it.y
            X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            n_c = len(np.unique(y_raw))
            aucs, lls, brs = [], [], []
            for f_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y_raw)), y_raw)):
                X_tr, X_te = prep_for_xgb(_pos_idx(X_raw, tr_idx), _pos_idx(X_m, te_idx))
                y_tr_fold = y_raw[tr_idx]
                if mode == "meanimp":
                    X_tr_use, X_te_use = apply_train_mean_impute(X_tr, X_te)
                    y_tr_use = y_tr_fold
                else:
                    X_tr_use, y_tr_use = apply_miss_aug(X_tr, y_tr_fold, seed=1000 + idx_ds * 31 + f_i)
                    X_te_use = X_te
                proba = _fit_predict_tuned(algo, "clf", X_tr_use, y_tr_use, X_te_use, n_c, seed=42 + f_i)
                proba = np.clip(np.asarray(proba[:, :n_c], dtype=np.float64), 1e-7, 1.0 - 1e-7)
                proba = proba / proba.sum(axis=1, keepdims=True)
                aucs.append(
                    roc_auc_score(y_raw[te_idx], proba[:, 1])
                    if n_c == 2
                    else roc_auc_score(y_raw[te_idx], proba, multi_class="ovr", average="macro")
                )
                lls.append(log_loss(y_raw[te_idx], proba, labels=list(range(n_c))))
                brs.append(multiclass_brier(y_raw[te_idx], proba))
            per.append({
                "name": it.name,
                "auc": float(np.nanmean(aucs)),
                "logloss": float(np.nanmean(lls)),
                "brier": float(np.nanmean(brs)),
            })
        clf_out[vname] = {
            "mean_auc": float(np.mean([p["auc"] for p in per])),
            "mean_logloss": float(np.mean([p["logloss"] for p in per])),
            "mean_brier": float(np.mean([p["brier"] for p in per])),
            "per_dataset": per,
        }
        print(
            f"[{vname:18s}] done in {time.time()-t0:5.1f}s | "
            f"AUC={clf_out[vname]['mean_auc']:.4f} LL={clf_out[vname]['mean_logloss']:.4f} Brier={clf_out[vname]['mean_brier']:.4f}",
            flush=True,
        )
        res_all["classification"] = clf_out
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")

    # Summary vs OmniTabICL M3/M4
    omni = json.loads((REPO_ROOT / "results/eval_stress_probe.json").read_text(encoding="utf-8"))
    print("\n--- Regression Summary vs OmniTabICL M4 (nRMSE ↓, asym_test_mcar_50) ---", flush=True)
    m4_v = [p["nrmse"] for p in omni["regression"]["M4"]["asym_test_mcar_50"]["per_dataset"]]
    m4_m = omni["regression"]["M4"]["asym_test_mcar_50"]["mean_nrmse"]
    print(f"  OmniTabICL M4 : {m4_m:.4f}", flush=True)
    for vname, _, _ in variants:
        gv = [p["nrmse"] for p in res_all["regression"][vname]["per_dataset"]]
        gm = res_all["regression"][vname]["mean_nrmse"]
        print(f"  {vname:16s}: {gm:.4f} (M4-GBDT={m4_m-gm:+.4f}, p={safe_wilcoxon(m4_v, gv):.4f})", flush=True)

    print("\n--- Classification Summary vs OmniTabICL M3 (asym_test_mcar_50) ---", flush=True)
    for metric in ("auc", "logloss", "brier"):
        m3_v = [p[metric] for p in omni["classification"]["M3"]["asym_test_mcar_50"]["per_dataset"]]
        m3_m = omni["classification"]["M3"]["asym_test_mcar_50"][f"mean_{metric}"]
        print(f"  [{metric}] OmniTabICL M3 = {m3_m:.4f}", flush=True)
        for vname, _, _ in variants:
            gv = [p[metric] for p in res_all["classification"][vname]["per_dataset"]]
            gm = res_all["classification"][vname][f"mean_{metric}"]
            print(f"    {vname:16s}: {gm:.4f} (M3-GBDT={m3_m-gm:+.4f}, p={safe_wilcoxon(m3_v, gv):.4f})", flush=True)


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    out_path = REPO_ROOT / "results/eval_asym_fair_gbdt.json"
    res_all = {}
    run_reg(reg_items, out_path, res_all)
    run_clf(clf_items, out_path, res_all)
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
