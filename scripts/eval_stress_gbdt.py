"""Evaluate Tuned XGBoost & Tuned LightGBM on the stress-test regimes
(mcar_50, mcar_70, asym_test_mcar_50) using the exact same folds, seeds,
and leak-free per-fold HPO as `eval_gbdt_tuned.py` and `eval_stress_probe.py`.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_stress_gbdt.py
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


def run_reg(reg_items, regimes, out_path: Path, res_all: dict):
    print("\n================ GBDT-TUNED REGRESSION STRESS PROBE (11 TabArena) ================", flush=True)
    reg_out = {}
    for algo in ("xgboost_tuned", "lightgbm_tuned"):
        t0 = time.time()
        reg_out[algo] = {}
        for reg in regimes:
            per = []
            for idx_ds, it in enumerate(reg_items):
                X_raw = it.X if hasattr(it, "X") else it["X"]
                y_raw = it.y if hasattr(it, "y") else it["y"]
                name = it.name if hasattr(it, "name") else it["name"]
                X_m = inject_stress(X_raw, "mcar_50" if reg == "asym_test_mcar_50" else reg, seed=42 + idx_ds * 17)
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                nrmses = []
                for f_i, (tr_idx, te_idx) in enumerate(kf.split(np.zeros(len(y_raw)))):
                    X_tr_raw = _pos_idx(X_raw if reg == "asym_test_mcar_50" else X_m, tr_idx)
                    X_te_raw = _pos_idx(X_m, te_idx)
                    X_tr, X_te = prep_for_xgb(X_tr_raw, X_te_raw)
                    pred = _fit_predict_tuned(algo, "reg", X_tr, y_raw[tr_idx], X_te, 1, seed=42 + f_i)
                    rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                    sd = float(np.std(y_raw[te_idx])) + 1e-12
                    nrmses.append(rmse / sd)
                per.append({"name": name, "nrmse": float(np.mean(nrmses))})
            reg_out[algo][reg] = {
                "mean_nrmse": float(np.mean([p["nrmse"] for p in per])),
                "per_dataset": per,
            }
        print(f"[{algo}] done in {time.time()-t0:.1f}s: " +
              ", ".join(f"{r}={reg_out[algo][r]['mean_nrmse']:.4f}" for r in regimes), flush=True)
        res_all["regression"] = reg_out
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")


def run_clf(clf_items, regimes, out_path: Path, res_all: dict):
    print("\n================ GBDT-TUNED CLASSIFICATION STRESS PROBE (25 TabArena) ================", flush=True)
    clf_out = {}
    for algo in ("xgboost_tuned", "lightgbm_tuned"):
        t0 = time.time()
        clf_out[algo] = {}
        for reg in regimes:
            per = []
            for idx_ds, it in enumerate(clf_items):
                X_raw, y_raw = it.X, it.y
                X_m = inject_stress(X_raw, "mcar_50" if reg == "asym_test_mcar_50" else reg, seed=42 + idx_ds * 17)
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                n_c = len(np.unique(y_raw))
                aucs, lls, brs = [], [], []
                for f_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y_raw)), y_raw)):
                    X_tr_raw = _pos_idx(X_raw if reg == "asym_test_mcar_50" else X_m, tr_idx)
                    X_te_raw = _pos_idx(X_m, te_idx)
                    X_tr, X_te = prep_for_xgb(X_tr_raw, X_te_raw)
                    proba = _fit_predict_tuned(algo, "clf", X_tr, y_raw[tr_idx], X_te, n_c, seed=42 + f_i)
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
            clf_out[algo][reg] = {
                "mean_auc": float(np.mean([p["auc"] for p in per])),
                "mean_logloss": float(np.mean([p["logloss"] for p in per])),
                "mean_brier": float(np.mean([p["brier"] for p in per])),
                "per_dataset": per,
            }
        print(f"[{algo}] done in {time.time()-t0:.1f}s", flush=True)
        res_all["classification"] = clf_out
        out_path.write_text(json.dumps(res_all, indent=2), encoding="utf-8")

    # Print comparison vs OmniTabICL M3 / M4
    omni = json.loads((REPO_ROOT / "results/eval_stress_probe.json").read_text(encoding="utf-8"))
    print("\n--- Regression Comparison vs OmniTabICL M4 (nRMSE ↓) ---", flush=True)
    for reg in regimes:
        m4_v = [p["nrmse"] for p in omni["regression"]["M4"][reg]["per_dataset"]]
        m4_m = omni["regression"]["M4"][reg]["mean_nrmse"]
        line = f"  {reg:18s} | Omni-M4={m4_m:.4f}"
        for algo in ("xgboost_tuned", "lightgbm_tuned"):
            gv = [p["nrmse"] for p in res_all["regression"][algo][reg]["per_dataset"]]
            gm = res_all["regression"][algo][reg]["mean_nrmse"]
            line += f" | {algo}={gm:.4f} (M4-GBDT={m4_m-gm:+.4f}, p={safe_wilcoxon(m4_v, gv):.4f})"
        print(line, flush=True)

    print("\n--- Classification Comparison vs OmniTabICL M3 ---", flush=True)
    for metric, arrow in [("auc", "↑"), ("logloss", "↓"), ("brier", "↓")]:
        print(f"  Metric: {metric} ({arrow})", flush=True)
        for reg in regimes:
            m3_v = [p[metric] for p in omni["classification"]["M3"][reg]["per_dataset"]]
            m3_m = omni["classification"]["M3"][reg][f"mean_{metric}"]
            line = f"    {reg:18s} | Omni-M3={m3_m:.4f}"
            for algo in ("xgboost_tuned", "lightgbm_tuned"):
                gv = [p[metric] for p in res_all["classification"][algo][reg]["per_dataset"]]
                gm = res_all["classification"][algo][reg][f"mean_{metric}"]
                line += f" | {algo}={gm:.4f} (M3-GBDT={m3_m-gm:+.4f}, p={safe_wilcoxon(m3_v, gv):.4f})"
            print(line, flush=True)


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    regimes = ["mcar_50", "mcar_70", "asym_test_mcar_50"]
    out_path = REPO_ROOT / "results/eval_stress_gbdt.json"
    res_all = {}
    run_reg(reg_items, regimes, out_path, res_all)
    run_clf(clf_items, regimes, out_path, res_all)
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
