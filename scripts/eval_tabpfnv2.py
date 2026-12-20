"""Evaluate TabPFNv2 (native NaN handling, ModelVersion.V2, n_estimators=4)
on the full 36-dataset TabArena benchmark suite (11 regression + 25 classification)
across all 5 symmetric regimes + `asym_test_mcar_50` (Train Clean -> Test 50% MCAR).

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_tabpfnv2.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_stress_probe import inject_stress, multiclass_brier, safe_wilcoxon  # noqa: E402
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness  # noqa: E402

warnings.filterwarnings("ignore")


def get_masked_X(X_raw, y_raw, reg: str, seed: int):
    if reg == "asym_test_mcar_50":
        return inject_stress(X_raw, "mcar_50", seed=seed)
    X_m, _ = inject_missingness(X_raw, y_raw, reg, seed=seed)
    return X_m


def run_reg(reg_items, regimes, out_path: Path, res_all: dict):
    print("\n================ TABPFN-V2 REGRESSION (11 TabArena, 5-fold, E=4) ================", flush=True)
    reg_out = {}
    for reg in regimes:
        t0 = time.time()
        per = []
        for idx_ds, it in enumerate(reg_items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m = get_masked_X(X_raw, y_raw, reg, seed=42 + idx_ds * 17)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            nrmses = []
            for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                X_tr = _pos_idx(X_raw if reg == "asym_test_mcar_50" else X_m, tr_idx)
                X_te = _pos_idx(X_m, te_idx)
                model = TabPFNRegressor(
                    model_path=r"C:\Users\yurim\AppData\Roaming\tabpfn\tabpfn-v3-regressor-v3_default.ckpt",
                    device="cuda",
                    n_estimators=4,
                    random_state=42,
                )
                model.fit(X_tr, y_raw[tr_idx])
                pred = np.asarray(model.predict(X_te), dtype=np.float64).reshape(-1)
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        reg_out[reg] = {
            "mean_nrmse": float(np.mean([p["nrmse"] for p in per])),
            "per_dataset": per,
        }
        print(f"  [reg] {reg:20s} nRMSE={reg_out[reg]['mean_nrmse']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        res_all["regression"] = reg_out
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")


def run_clf(clf_items, regimes, out_path: Path, res_all: dict):
    print("\n================ TABPFN-V2 CLASSIFICATION (25 TabArena, 5-fold, E=4) ================", flush=True)
    clf_out = {}
    for reg in regimes:
        t0 = time.time()
        per = []
        for idx_ds, it in enumerate(clf_items):
            X_raw, y_raw = it.X, it.y
            X_m = get_masked_X(X_raw, y_raw, reg, seed=42 + idx_ds * 17)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            n_c = len(np.unique(y_raw))
            aucs, lls, brs = [], [], []
            for tr_idx, te_idx in skf.split(np.zeros(len(y_raw)), y_raw):
                X_tr = _pos_idx(X_raw if reg == "asym_test_mcar_50" else X_m, tr_idx)
                X_te = _pos_idx(X_m, te_idx)
                model = TabPFNClassifier.create_default_for_version(
                    ModelVersion.V2, device="cuda", n_estimators=4, random_state=42
                )
                model.fit(X_tr, y_raw[tr_idx])
                proba = np.asarray(model.predict_proba(X_te), dtype=np.float64)
                proba = np.clip(proba[:, :n_c], 1e-7, 1.0 - 1e-7)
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
        clf_out[reg] = {
            "mean_auc": float(np.mean([p["auc"] for p in per])),
            "mean_logloss": float(np.mean([p["logloss"] for p in per])),
            "mean_brier": float(np.mean([p["brier"] for p in per])),
            "per_dataset": per,
        }
        print(
            f"  [clf] {reg:20s} AUC={clf_out[reg]['mean_auc']:.4f} "
            f"LL={clf_out[reg]['mean_logloss']:.4f} Brier={clf_out[reg]['mean_brier']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        res_all["classification"] = clf_out
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30", "asym_test_mcar_50"]
    out_path = REPO_ROOT / "results/eval_tabpfnv2.json"
    res_all = {}
    run_reg(reg_items, regimes, out_path, res_all)
    run_clf(clf_items, regimes, out_path, res_all)
    print(f"\nSaved TabPFNv2 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
