"""Backfill missing per-dataset `eval_step-05000_asym50.json` files for M2 (reg/clf),
M3 (reg, seed 42), and M4 (clf), then compute unified Table 3 paired Wilcoxon p-values
against M3 for BOTH regression and classification.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_missing_asym50.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_stress_probe import build_inferencer, inject_stress, multiclass_brier, safe_wilcoxon  # noqa: E402
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx  # noqa: E402


def eval_reg_asym50(run_name: str, reg_items, device: str = "cuda") -> dict:
    run_dir = REPO_ROOT / "results/runs" / run_name
    out_path = run_dir / "eval_step-05000_asym50.json"
    ckpt = str(run_dir / "step-05000.pt")
    t0 = time.time()
    inf = build_inferencer("reg", ckpt, device=device, n_estimators=4)
    per = []
    for idx_ds, it in enumerate(reg_items):
        X_raw = it.X if hasattr(it, "X") else it["X"]
        y_raw = it.y if hasattr(it, "y") else it["y"]
        name = it.name if hasattr(it, "name") else it["name"]
        X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        nrmses = []
        for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
            pred = inf.predict(_pos_idx(X_raw, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
            rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
            sd = float(np.std(y_raw[te_idx])) + 1e-12
            nrmses.append(rmse / sd)
        per.append({"name": name, "nrmse": float(np.mean(nrmses))})
    mean_nrmse = float(np.mean([p["nrmse"] for p in per]))
    payload = {"name": run_name, "mean_nrmse": mean_nrmse, "per_dataset": per}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [REG {run_name}] asym50 nRMSE={mean_nrmse:.4f} ({time.time() - t0:.1f}s) -> {out_path}", flush=True)
    del inf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def eval_clf_asym50(run_name: str, clf_items, device: str = "cuda") -> dict:
    run_dir = REPO_ROOT / "results/runs" / run_name
    out_path = run_dir / "eval_step-05000_asym50.json"
    ckpt = str(run_dir / "step-05000.pt")
    t0 = time.time()
    inf = build_inferencer("clf", ckpt, device=device, n_estimators=4)
    per = []
    for idx_ds, it in enumerate(clf_items):
        X_raw, y_raw, name = it.X, it.y, it.name
        X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        n_c = len(np.unique(y_raw))
        aucs, lls, brs = [], [], []
        for tr_idx, te_idx in skf.split(np.zeros(len(y_raw)), y_raw):
            proba = inf.predict_proba(_pos_idx(X_raw, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
            proba = np.clip(proba, 1e-7, 1.0 - 1e-7)
            proba = proba / proba.sum(axis=1, keepdims=True)
            y_te = y_raw[te_idx]
            auc = roc_auc_score(y_te, proba[:, 1]) if n_c == 2 else roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
            aucs.append(float(auc))
            lls.append(float(log_loss(y_te, proba, labels=list(range(n_c)))))
            brs.append(multiclass_brier(y_te, proba))
        per.append({"name": name, "auc": float(np.mean(aucs)), "logloss": float(np.mean(lls)), "brier": float(np.mean(brs))})
    payload = {
        "name": run_name,
        "mean_auc": float(np.mean([p["auc"] for p in per])),
        "mean_logloss": float(np.mean([p["logloss"] for p in per])),
        "mean_brier": float(np.mean([p["brier"] for p in per])),
        "per_dataset": per,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"  [CLF {run_name}] asym50 AUC={payload['mean_auc']:.4f} LL={payload['mean_logloss']:.4f} "
        f"Brier={payload['mean_brier']:.4f} ({time.time() - t0:.1f}s) -> {out_path}",
        flush=True,
    )
    del inf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def print_unified_table3_pvalues(m3_reg_payload: dict):
    res_dir = REPO_ROOT / "results"
    sp = json.loads((res_dir / "eval_stress_probe.json").read_text(encoding="utf-8"))
    af = json.loads((res_dir / "eval_asym_fair_gbdt.json").read_text(encoding="utf-8"))
    tp2 = json.loads((res_dir / "eval_tabpfnv2.json").read_text(encoding="utf-8"))
    tp2r = json.loads((res_dir / "eval_tabpfnv2_reg.json").read_text(encoding="utf-8"))

    m3_vals = [p["nrmse"] for p in m3_reg_payload["per_dataset"]]
    m3_mean = float(np.mean(m3_vals))

    print("\n=== Unified Table 3 Regression p-values (each baseline vs OmniTabICL M3) ===", flush=True)
    baselines = [
        ("Official TabICLv2 (B0)", sp["regression"]["B0"]["asym_test_mcar_50"]["per_dataset"]),
        ("XGBoost-Tuned + MeanImp", af["regression"]["xgboost_meanimp"]["per_dataset"]),
        ("LightGBM-Tuned + MeanImp", af["regression"]["lightgbm_meanimp"]["per_dataset"]),
        ("XGBoost-Tuned + MissAug", af["regression"]["xgboost_missaug"]["per_dataset"]),
        ("LightGBM-Tuned + MissAug", af["regression"]["lightgbm_missaug"]["per_dataset"]),
        ("TabPFNv2 (Native NaN)", tp2r["asym_test_mcar_50"]["per_dataset"]),
        ("TabPFN-v3 (233MB)", tp2["regression"]["asym_test_mcar_50"]["per_dataset"]),
    ]
    for label, per in baselines:
        b_vals = [p["nrmse"] for p in per]
        bm = float(np.mean(b_vals))
        p = safe_wilcoxon(m3_vals, b_vals)
        print(f"  {label:28s}: {bm:.4f} | M3 - base = {m3_mean - bm:+.4f} | Wilcoxon p = {p:.4f}", flush=True)


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n================ BACKFILLING MISSING ASYM50 JSONS ================", flush=True)
    eval_reg_asym50("m2_reg", reg_items, device=device)
    m3_reg = eval_reg_asym50("m3_reg", reg_items, device=device)
    eval_clf_asym50("m2_clf", clf_items, device=device)
    eval_clf_asym50("m4_clf", clf_items, device=device)
    print_unified_table3_pvalues(m3_reg)


if __name__ == "__main__":
    main()
