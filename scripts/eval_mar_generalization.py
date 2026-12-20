"""Zero-shot generalization to an unseen 5th missingness mechanism: MAR (Missing At Random, 30%).

OmniTabICL is post-trained exclusively on four missingness families (MCAR, Block,
MNAR-Censoring, MNAR-Informative). This benchmark evaluates whether the frozen delta
checkpoints generalize zero-shot to classical MAR (Rubin, 1976), where missingness in
target columns is governed by a logistic function of strictly observed driver columns.

Evaluates on all 36 TabArena datasets (11 regression + 25 classification, 5-fold CV):
  - Official TabICLv2 (B0)
  - OmniTabICL M1, M1+CCMM, M3, M4
  - Tuned XGBoost & Tuned LightGBM (leak-free per-fold HPO, matching Tables 1-2)

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_mar_generalization.py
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
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_gbdt_tuned import _fit_predict_tuned  # noqa: E402
from eval_stress_probe import build_inferencer, multiclass_brier, safe_wilcoxon  # noqa: E402
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _apply_mask, _pos_idx, prep_for_xgb  # noqa: E402

warnings.filterwarnings("ignore")


def _col_to_standardized_float(X, col_idx: int) -> np.ndarray:
    """Convert any numeric or categorical column into a standardized finite float vector."""
    if isinstance(X, pd.DataFrame):
        s = X.iloc[:, col_idx]
        if pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        else:
            v = pd.Categorical(s).codes.astype(np.float64)
            v[v < 0] = np.nan
    else:
        v = np.asarray(X[:, col_idx], dtype=np.float64)
    finite = np.isfinite(v)
    if finite.any():
        mu = float(np.mean(v[finite]))
        sd = float(np.std(v[finite])) + 1e-8
        v = np.where(finite, (v - mu) / sd, 0.0)
    else:
        v = np.zeros_like(v)
    return v


def _solve_logistic_intercept(logits: np.ndarray, target_rate: float) -> float:
    """Find intercept b so mean(sigmoid(logits + b)) == target_rate via bisection."""
    lo, hi = -20.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(logits + mid, -30.0, 30.0)))
        if float(np.mean(p)) < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def inject_mar(X, overall_rate: float = 0.30, slope: float = 2.0, seed: int = 42):
    """Textbook MAR: 30% driver columns stay observed; remaining columns have logistic
    missingness conditioned strictly on standardized driver columns, calibrated to overall_rate.
    """
    n_rows, n_cols = X.shape
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_rows, n_cols), dtype=bool)

    if n_cols < 2:
        mask = rng.random((n_rows, n_cols)) < overall_rate
    else:
        n_drivers = max(1, min(n_cols - 1, int(round(n_cols * 0.30))))
        perm = rng.permutation(n_cols)
        driver_cols = perm[:n_drivers]
        target_cols = perm[n_drivers:]

        Z = np.column_stack([_col_to_standardized_float(X, int(c)) for c in driver_cols])  # (N, n_drivers)
        col_rate = min(0.85, overall_rate * n_cols / len(target_cols))

        for c in target_cols:
            w = rng.standard_normal(n_drivers)
            w = w / (np.linalg.norm(w) + 1e-8)
            score = Z @ w
            sd = float(np.std(score))
            if sd > 1e-8:
                score = (score - float(np.mean(score))) / sd
            logits = slope * score
            b = _solve_logistic_intercept(logits, col_rate)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits + b, -30.0, 30.0)))
            mask[:, int(c)] = rng.random(n_rows) < probs

    # Safety: avoid 100% NaN column or row
    for j in range(n_cols):
        if mask[:, j].all():
            mask[rng.integers(0, n_rows), j] = False
    for i in range(n_rows):
        if mask[i, :].all():
            mask[i, rng.integers(0, n_cols)] = False

    return _apply_mask(X, mask)


def eval_mar_reg(reg_items, device: str = "cuda") -> dict:
    icl_models = [
        ("B0", None),
        ("M1", str(REPO_ROOT / "results/runs/m1_reg/step-05000.pt")),
        ("M1+CCMM", str(REPO_ROOT / "results/runs/m1c_reg/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_reg/step-05000.pt")),
        ("M4", str(REPO_ROOT / "results/runs/m4_reg/step-05000.pt")),
    ]
    out = {}
    print("\n================ UNSEEN MAR-30% REGRESSION (11 TabArena, 5-fold) ================", flush=True)

    for mname, ckpt in icl_models:
        t0 = time.time()
        inf = build_inferencer("reg", ckpt, device=device, n_estimators=4)
        per = []
        for idx_ds, it in enumerate(reg_items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m = inject_mar(X_raw, overall_rate=0.30, seed=42 + idx_ds * 17)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            nrmses = []
            for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                pred = inf.predict(_pos_idx(X_m, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        out[mname] = {"mean_nrmse": float(np.mean([p["nrmse"] for p in per])), "per_dataset": per}
        print(f"  [{mname:15s}] nRMSE={out[mname]['mean_nrmse']:.4f} ({time.time() - t0:.1f}s)", flush=True)
        del inf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for algo, label in [("xgboost_tuned", "XGBoost-Tuned"), ("lightgbm_tuned", "LightGBM-Tuned")]:
        t0 = time.time()
        per = []
        for idx_ds, it in enumerate(reg_items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m = inject_mar(X_raw, overall_rate=0.30, seed=42 + idx_ds * 17)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            nrmses = []
            for fold_i, (tr_idx, te_idx) in enumerate(kf.split(np.zeros(len(y_raw)))):
                X_tr_p, X_te_p = prep_for_xgb(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                pred = _fit_predict_tuned(algo, "reg", X_tr_p, y_raw[tr_idx], X_te_p, 1, seed=42 + fold_i)
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        out[label] = {"mean_nrmse": float(np.mean([p["nrmse"] for p in per])), "per_dataset": per}
        print(f"  [{label:15s}] nRMSE={out[label]['mean_nrmse']:.4f} ({time.time() - t0:.1f}s)", flush=True)

    return out


def eval_mar_clf(clf_items, device: str = "cuda") -> dict:
    icl_models = [
        ("B0", None),
        ("M1", str(REPO_ROOT / "results/runs/m1_clf/step-05000.pt")),
        ("M1+CCMM", str(REPO_ROOT / "results/runs/m1c_clf/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_clf/step-05000.pt")),
        ("M4", str(REPO_ROOT / "results/runs/m4_clf/step-05000.pt")),
    ]
    out = {}
    print("\n================ UNSEEN MAR-30% CLASSIFICATION (25 TabArena, 5-fold) ================", flush=True)

    for mname, ckpt in icl_models:
        t0 = time.time()
        inf = build_inferencer("clf", ckpt, device=device, n_estimators=4)
        per = []
        for idx_ds, it in enumerate(clf_items):
            X_raw, y_raw, name = it.X, it.y, it.name
            X_m = inject_mar(X_raw, overall_rate=0.30, seed=42 + idx_ds * 17)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            n_c = len(np.unique(y_raw))
            aucs, lls, brs = [], [], []
            for tr_idx, te_idx in skf.split(np.zeros(len(y_raw)), y_raw):
                proba = inf.predict_proba(_pos_idx(X_m, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
                proba = np.clip(proba, 1e-7, 1.0 - 1e-7)
                proba = proba / proba.sum(axis=1, keepdims=True)
                y_te = y_raw[te_idx]
                auc = roc_auc_score(y_te, proba[:, 1]) if n_c == 2 else roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
                aucs.append(float(auc))
                lls.append(float(log_loss(y_te, proba, labels=list(range(n_c)))))
                brs.append(multiclass_brier(y_te, proba))
            per.append({"name": name, "auc": float(np.mean(aucs)), "logloss": float(np.mean(lls)), "brier": float(np.mean(brs))})
        out[mname] = {
            "mean_auc": float(np.mean([p["auc"] for p in per])),
            "mean_logloss": float(np.mean([p["logloss"] for p in per])),
            "mean_brier": float(np.mean([p["brier"] for p in per])),
            "per_dataset": per,
        }
        print(
            f"  [{mname:15s}] AUC={out[mname]['mean_auc']:.4f} LL={out[mname]['mean_logloss']:.4f} "
            f"Brier={out[mname]['mean_brier']:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        del inf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for algo, label in [("xgboost_tuned", "XGBoost-Tuned"), ("lightgbm_tuned", "LightGBM-Tuned")]:
        t0 = time.time()
        per = []
        for idx_ds, it in enumerate(clf_items):
            X_raw, y_raw, name = it.X, it.y, it.name
            X_m = inject_mar(X_raw, overall_rate=0.30, seed=42 + idx_ds * 17)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            n_c = len(np.unique(y_raw))
            aucs, lls, brs = [], [], []
            for fold_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y_raw)), y_raw)):
                X_tr_p, X_te_p = prep_for_xgb(_pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx))
                proba = _fit_predict_tuned(algo, "clf", X_tr_p, y_raw[tr_idx], X_te_p, n_c, seed=42 + fold_i)
                proba = np.clip(proba, 1e-7, 1.0 - 1e-7)
                proba = proba / proba.sum(axis=1, keepdims=True)
                y_te = y_raw[te_idx]
                auc = roc_auc_score(y_te, proba[:, 1]) if n_c == 2 else roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
                aucs.append(float(auc))
                lls.append(float(log_loss(y_te, proba, labels=list(range(n_c)))))
                brs.append(multiclass_brier(y_te, proba))
            per.append({"name": name, "auc": float(np.mean(aucs)), "logloss": float(np.mean(lls)), "brier": float(np.mean(brs))})
        out[label] = {
            "mean_auc": float(np.mean([p["auc"] for p in per])),
            "mean_logloss": float(np.mean([p["logloss"] for p in per])),
            "mean_brier": float(np.mean([p["brier"] for p in per])),
            "per_dataset": per,
        }
        print(
            f"  [{label:15s}] AUC={out[label]['mean_auc']:.4f} LL={out[label]['mean_logloss']:.4f} "
            f"Brier={out[label]['mean_brier']:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    return out


def format_summary_md(res: dict) -> str:
    lines = ["# Zero-Shot Generalization to Unseen MAR-30% Missingness (36 TabArena Datasets)\n"]

    reg = res["regression"]
    b0_r = [p["nrmse"] for p in reg["B0"]["per_dataset"]]
    lines.append("## Regression (11 Datasets, nRMSE ↓)\n")
    lines.append("| Model | MAR-30% nRMSE (↓) | Δ vs B0 | Wilcoxon p vs B0 |")
    lines.append("|---|---:|---:|---:|")
    for mname, d in reg.items():
        vals = [p["nrmse"] for p in d["per_dataset"]]
        p = safe_wilcoxon(vals, b0_r) if mname != "B0" else 1.0
        lines.append(f"| {mname} | {d['mean_nrmse']:.4f} | {d['mean_nrmse'] - reg['B0']['mean_nrmse']:+.4f} | {p:.4f} |")

    clf = res["classification"]
    b0_a = [p["auc"] for p in clf["B0"]["per_dataset"]]
    b0_l = [p["logloss"] for p in clf["B0"]["per_dataset"]]
    b0_b = [p["brier"] for p in clf["B0"]["per_dataset"]]
    lines.append("\n## Classification (25 Datasets, AUC ↑, Log-Loss ↓, Brier ↓)\n")
    lines.append("| Model | AUC (↑) | p vs B0 | Log-Loss (↓) | p vs B0 | Brier (↓) | p vs B0 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mname, d in clf.items():
        va = [p["auc"] for p in d["per_dataset"]]
        vl = [p["logloss"] for p in d["per_dataset"]]
        vb = [p["brier"] for p in d["per_dataset"]]
        pa = safe_wilcoxon(va, b0_a) if mname != "B0" else 1.0
        pl = safe_wilcoxon(vl, b0_l) if mname != "B0" else 1.0
        pb = safe_wilcoxon(vb, b0_b) if mname != "B0" else 1.0
        lines.append(f"| {mname} | {d['mean_auc']:.4f} | {pa:.4f} | {d['mean_logloss']:.4f} | {pl:.4f} | {d['mean_brier']:.4f} | {pb:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    res = {
        "regression": eval_mar_reg(reg_items, device=device),
        "classification": eval_mar_clf(clf_items, device=device),
    }

    out_json = REPO_ROOT / "results/eval_mar_generalization.json"
    out_md = REPO_ROOT / "results/summary_mar_generalization.md"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md_text = format_summary_md(res)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    print(f"Saved: {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
