"""Stress-test probe: Missingness-rate sweep (10/30/50/70%), Asymmetric Train-Clean->Test-Missing,
and Classification Calibration (Log-Loss, Brier Score) on the full 36-dataset TabArena suite.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_stress_probe.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from probe_missingness import _apply_mask, _pos_idx  # noqa: E402


def inject_stress(X, regime: str, seed: int = 42):
    """Inject missingness for rate-sweep / block regimes."""
    n_rows, n_cols = X.shape
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_rows, n_cols), dtype=bool)

    if regime.startswith("mcar_"):
        rate = int(regime.split("_")[1]) / 100.0
        mask = rng.random((n_rows, n_cols)) < rate
    elif regime == "block_50":
        n_mcols = max(1, int(round(n_cols * 0.70)))
        n_mrows = max(1, int(round(n_rows * 0.70)))
        cols = rng.choice(n_cols, size=n_mcols, replace=False)
        rows = rng.choice(n_rows, size=n_mrows, replace=False)
        mask[np.ix_(rows, cols)] = True
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Safety: avoid 100% NaN column or row
    for j in range(n_cols):
        if mask[:, j].all():
            mask[rng.integers(0, n_rows), j] = False
    for i in range(n_rows):
        if mask[i, :].all():
            mask[i, rng.integers(0, n_cols)] = False

    return _apply_mask(X, mask)


def safe_wilcoxon(a: list[float], b: list[float]) -> float:
    diff = np.asarray(a) - np.asarray(b)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float("nan")


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    n_classes = proba.shape[1]
    y_oh = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((proba - y_oh) ** 2, axis=1)))


def build_inferencer(task: str, ckpt: str | None, device: str = "cuda", n_estimators: int = 4):
    if ckpt is None:
        cfg = MissTabICLConfig(task=task, use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
        model = MissTabICL.from_official(cfg, device=device)
    else:
        model, _ = MissTabICL.load_delta(ckpt, device=device)
    return MissTabICLInferencer(model, n_estimators=n_estimators, device=device, seed=42)


def run_regression_probe(reg_items, out_path: Path, results_all: dict, device: str = "cuda"):
    regimes = ["mcar_10", "mcar_30", "mcar_50", "mcar_70", "block_50", "asym_test_mcar_50"]
    models = [
        ("B0", None),
        ("M1", str(REPO_ROOT / "results/runs/m1_reg/step-05000.pt")),
        ("M4", str(REPO_ROOT / "results/runs/m4_reg/step-05000.pt")),
    ]
    reg_out = {}
    print("\n================ REGRESSION STRESS PROBE (11 TabArena, 5-fold) ================", flush=True)
    for mname, ckpt in models:
        t0 = time.time()
        inf = build_inferencer("reg", ckpt, device=device, n_estimators=4)
        reg_out[mname] = {}
        for reg in regimes:
            per = []
            for idx_ds, it in enumerate(reg_items):
                X_raw = it.X if hasattr(it, "X") else it["X"]
                y_raw = it.y if hasattr(it, "y") else it["y"]
                name = it.name if hasattr(it, "name") else it["name"]

                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                nrmses = []
                if reg == "asym_test_mcar_50":
                    X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
                    for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                        X_tr = _pos_idx(X_raw, tr_idx)
                        X_te = _pos_idx(X_m, te_idx)
                        pred = inf.predict(X_tr, y_raw[tr_idx], X_te)
                        rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                        sd = float(np.std(y_raw[te_idx])) + 1e-12
                        nrmses.append(rmse / sd)
                else:
                    X_m = inject_stress(X_raw, reg, seed=42 + idx_ds * 17)
                    for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                        pred = inf.predict(_pos_idx(X_m, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
                        rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                        sd = float(np.std(y_raw[te_idx])) + 1e-12
                        nrmses.append(rmse / sd)
                per.append({"name": name, "nrmse": float(np.mean(nrmses))})
            reg_out[mname][reg] = {
                "mean_nrmse": float(np.mean([p["nrmse"] for p in per])),
                "per_dataset": per,
            }
        print(f"[{mname}] done in {time.time()-t0:.1f}s: " +
              ", ".join(f"{r}={reg_out[mname][r]['mean_nrmse']:.4f}" for r in regimes), flush=True)
        results_all["regression"] = reg_out
        out_path.write_text(json.dumps(results_all, indent=2), encoding="utf-8")

    print("\n--- Regression Summary (nRMSE ↓, Δ vs B0, Wilcoxon p) ---", flush=True)
    for reg in regimes:
        b0_vals = [p["nrmse"] for p in reg_out["B0"][reg]["per_dataset"]]
        b0_m = reg_out["B0"][reg]["mean_nrmse"]
        line = f"{reg:18s} | B0={b0_m:.4f}"
        for mname in ("M1", "M4"):
            m_vals = [p["nrmse"] for p in reg_out[mname][reg]["per_dataset"]]
            mm = reg_out[mname][reg]["mean_nrmse"]
            p = safe_wilcoxon(m_vals, b0_vals)
            line += f" | {mname}={mm:.4f} ({mm-b0_m:+.4f}, p={p:.4f})"
        print(line, flush=True)


def run_classification_probe(clf_items, out_path: Path, results_all: dict, device: str = "cuda"):
    regimes = ["mcar_30", "mcar_50", "mcar_70", "asym_test_mcar_50"]
    models = [
        ("B0", None),
        ("M1", str(REPO_ROOT / "results/runs/m1_clf/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_clf/step-05000.pt")),
    ]
    clf_out = {}
    print("\n================ CLASSIFICATION STRESS & CALIBRATION PROBE (25 TabArena, 5-fold) ================", flush=True)
    for mname, ckpt in models:
        t0 = time.time()
        inf = build_inferencer("clf", ckpt, device=device, n_estimators=4)
        clf_out[mname] = {}
        for reg in regimes:
            per = []
            for idx_ds, it in enumerate(clf_items):
                X_raw = it.X
                y_raw = it.y
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                aucs, lls, briers = [], [], []
                if reg == "asym_test_mcar_50":
                    X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
                else:
                    X_m = inject_stress(X_raw, reg, seed=42 + idx_ds * 17)

                for tr_idx, te_idx in skf.split(np.zeros(len(y_raw)), y_raw):
                    X_tr = _pos_idx(X_raw if reg == "asym_test_mcar_50" else X_m, tr_idx)
                    X_te = _pos_idx(X_m, te_idx)
                    y_tr, y_te = y_raw[tr_idx], y_raw[te_idx]
                    proba = inf.predict_proba(X_tr, y_tr, X_te)
                    n_c = len(np.unique(y_raw))
                    proba = np.asarray(proba[:, :n_c], dtype=np.float64)
                    # Clip & renormalize for numerical safety in log_loss
                    proba = np.clip(proba, 1e-7, 1.0 - 1e-7)
                    proba = proba / proba.sum(axis=1, keepdims=True)
                    if n_c == 2:
                        aucs.append(roc_auc_score(y_te, proba[:, 1]))
                    else:
                        aucs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
                    lls.append(log_loss(y_te, proba, labels=list(range(n_c))))
                    briers.append(multiclass_brier(y_te, proba))
                per.append({
                    "name": it.name,
                    "auc": float(np.nanmean(aucs)),
                    "logloss": float(np.nanmean(lls)),
                    "brier": float(np.nanmean(briers)),
                })
            clf_out[mname][reg] = {
                "mean_auc": float(np.mean([p["auc"] for p in per])),
                "mean_logloss": float(np.mean([p["logloss"] for p in per])),
                "mean_brier": float(np.mean([p["brier"] for p in per])),
                "per_dataset": per,
            }
        print(f"[{mname}] done in {time.time()-t0:.1f}s", flush=True)
        results_all["classification"] = clf_out
        out_path.write_text(json.dumps(results_all, indent=2), encoding="utf-8")

    print("\n--- Classification Summary ---", flush=True)
    for metric, arrow in [("auc", "↑"), ("logloss", "↓"), ("brier", "↓")]:
        print(f"\nMetric: {metric} ({arrow})", flush=True)
        for reg in regimes:
            b0_vals = [p[metric] for p in clf_out["B0"][reg]["per_dataset"]]
            b0_m = clf_out["B0"][reg][f"mean_{metric}"]
            line = f"  {reg:18s} | B0={b0_m:.4f}"
            for mname in ("M1", "M3"):
                m_vals = [p[metric] for p in clf_out[mname][reg]["per_dataset"]]
                mm = clf_out[mname][reg][f"mean_{metric}"]
                p = safe_wilcoxon(m_vals, b0_vals)
                line += f" | {mname}={mm:.4f} ({mm-b0_m:+.4f}, p={p:.4f})"
            print(line, flush=True)


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    out_path = REPO_ROOT / "results/eval_stress_probe.json"
    results_all = {}
    run_regression_probe(reg_items, out_path, results_all, device="cuda")
    run_classification_probe(clf_items, out_path, results_all, device="cuda")
    print(f"\nSaved full probe results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
