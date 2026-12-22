"""Non-MCAR Asymmetric Test-Time Missingness Shift Probe + Zero-Train Context-Drop Sanity Check.

Evaluates existing Phase A checkpoints under clean training folds -> corrupted test queries for:
  1. `asym_test_block_50`     : 70% cols x 70% rows block mask (~49% missingness; matches `block_50`)
  2. `asym_test_mnar_censor_50`: alternating upper/lower 50% quantile censoring (0.85 in tail, 0.15 outside; ~50% missing)
  3. `asym_test_mnar_inf`     : target-correlated informative masking (half cols: 0.85 high-group / 0.15 low-group; other half: 0.20)
  4. `asym_test_mcar_50_ctx50`: zero-train distribution-matching sanity check for B0 (drop 50% MCAR on BOTH train context & test queries)

Outputs:
  - results/eval_asym_nonmcar.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from eval_stress_probe import build_inferencer, inject_stress, multiclass_brier, safe_wilcoxon  # noqa: E402
from probe_missingness import _apply_mask, _pos_idx, _to_float_view  # noqa: E402


def inject_nonmcar_stress(X, y: np.ndarray, regime: str, seed: int = 42):
    """Deterministic non-MCAR masks returning (X_masked, realized_rate)."""
    n_rows, n_cols = X.shape
    rng = np.random.default_rng(seed)

    if regime == "block_50":
        n_mcols = max(1, int(round(n_cols * 0.70)))
        n_mrows = max(1, int(round(n_rows * 0.70)))
        cols = rng.choice(n_cols, size=n_mcols, replace=False)
        rows = rng.choice(n_rows, size=n_mrows, replace=False)
        mask = np.zeros((n_rows, n_cols), dtype=bool)
        mask[np.ix_(rows, cols)] = True
    elif regime == "mnar_censor_50":
        mask = np.zeros((n_rows, n_cols), dtype=bool)
        arr, num_idx = _to_float_view(X)
        num_set = set(num_idx)
        for j in range(n_cols):
            if j in num_set:
                vals = arr[:, j]
                valid = np.isfinite(vals)
                if valid.sum() < 10:
                    mask[:, j] = rng.random(n_rows) < 0.50
                    continue
                thr = np.nanquantile(vals[valid], 0.50)
                cand = valid & (vals >= thr) if (j % 2 == 0) else valid & (vals <= thr)
                p = np.where(cand, 0.85, 0.15)
                mask[:, j] = rng.random(n_rows) < p
            else:
                mask[:, j] = rng.random(n_rows) < 0.50
    elif regime == "mnar_inf":
        mask = np.zeros((n_rows, n_cols), dtype=bool)
        y_arr = np.asarray(y, dtype=np.float64)
        uniq = np.unique(y_arr)
        if len(uniq) <= 10:
            high_group = (y_arr == uniq[-1])
        else:
            high_group = y_arr >= np.median(y_arr)
        n_mcols = max(1, n_cols // 2)
        cols = rng.choice(n_cols, size=n_mcols, replace=False)
        for j in cols:
            p = np.where(high_group, 0.85, 0.15)
            mask[:, j] = rng.random(n_rows) < p
        other_cols = [j for j in range(n_cols) if j not in set(cols)]
        if other_cols:
            mask[:, other_cols] = rng.random((n_rows, len(other_cols))) < 0.20
    else:
        raise ValueError(f"Unknown regime: {regime}")

    for j in range(n_cols):
        if mask[:, j].all():
            mask[rng.integers(0, n_rows), j] = False
    for i in range(n_rows):
        if mask[i, :].all():
            mask[i, rng.integers(0, n_cols)] = False
    return _apply_mask(X, mask), float(mask.mean())


def paired_ci_boot(a: list[float], b: list[float], seed: int = 42, n_boot: int = 10000) -> list[float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    out_path = REPO_ROOT / "results/eval_asym_nonmcar.json"

    regimes = ["block_50", "mnar_censor_50", "mnar_inf"]
    results = {"regression": {}, "classification": {}, "realized_rates": {"reg": {}, "clf": {}}}

    # Record realized missingness rates
    for reg in regimes:
        rr = [inject_nonmcar_stress(it.X, it.y, reg, seed=42 + i * 17)[1] for i, it in enumerate(reg_items)]
        rc = [inject_nonmcar_stress(it.X, it.y, reg, seed=42 + i * 17)[1] for i, it in enumerate(clf_items)]
        results["realized_rates"]["reg"][reg] = float(np.mean(rr))
        results["realized_rates"]["clf"][reg] = float(np.mean(rc))
    print("Realized mask rates:", json.dumps(results["realized_rates"], indent=2), flush=True)

    # Prebuild masked matrices
    reg_masks = {reg: [inject_nonmcar_stress(it.X, it.y, reg, seed=42 + i * 17)[0] for i, it in enumerate(reg_items)] for reg in regimes}
    clf_masks = {reg: [inject_nonmcar_stress(it.X, it.y, reg, seed=42 + i * 17)[0] for i, it in enumerate(clf_items)] for reg in regimes}

    # --- REGRESSION ---
    reg_models = [
        ("B0", None),
        ("Full-FT", str(REPO_ROOT / "results/runs/fullft_m1_reg/step-05000.pt")),
        ("M1", str(REPO_ROOT / "results/runs/m1_reg/step-05000.pt")),
        ("M1+QueryMask15", str(REPO_ROOT / "results/runs/m1_qmask_reg/step-05000.pt")),
        ("M1+CCMM", str(REPO_ROOT / "results/runs/m1c_reg/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_reg/step-05000.pt")),
    ]
    print("\n================ NON-MCAR ASYM SHIFT: REGRESSION (11 TabArena, 5-fold) ================", flush=True)
    for mname, ckpt in reg_models:
        t0 = time.time()
        inf = build_inferencer("reg", ckpt, device=device, n_estimators=4)
        results["regression"][mname] = {}
        for reg in regimes:
            per = []
            for idx_ds, it in enumerate(reg_items):
                X_raw, y_raw, name = it.X, it.y, it.name
                X_m = reg_masks[reg][idx_ds]
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                nrmses = []
                for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                    pred = inf.predict(_pos_idx(X_raw, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
                    rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                    sd = float(np.std(y_raw[te_idx])) + 1e-12
                    nrmses.append(rmse / sd)
                per.append({"name": name, "nrmse": float(np.mean(nrmses))})
            results["regression"][mname][reg] = {"mean_nrmse": float(np.mean([p["nrmse"] for p in per])), "per_dataset": per}
        # Also run B0 50%-context-drop sanity check on asym_test_mcar_50
        if mname == "B0":
            per = []
            for idx_ds, it in enumerate(reg_items):
                X_raw, y_raw, name = it.X, it.y, it.name
                X_m_te = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
                X_m_tr = inject_stress(X_raw, "mcar_50", seed=1042 + idx_ds * 17)
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                nrmses = []
                for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                    pred = inf.predict(_pos_idx(X_m_tr, tr_idx), y_raw[tr_idx], _pos_idx(X_m_te, te_idx))
                    rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                    sd = float(np.std(y_raw[te_idx])) + 1e-12
                    nrmses.append(rmse / sd)
                per.append({"name": name, "nrmse": float(np.mean(nrmses))})
            results["regression"]["B0_ctxdrop50_mcar50"] = {"mean_nrmse": float(np.mean([p["nrmse"] for p in per])), "per_dataset": per}
            print(f"  [B0 ctx_drop50 sanity on mcar_50] reg nRMSE={results['regression']['B0_ctxdrop50_mcar50']['mean_nrmse']:.4f}", flush=True)
        print(f"  [{mname:15s}] " + ", ".join(f"{r}={results['regression'][mname][r]['mean_nrmse']:.4f}" for r in regimes) + f" ({time.time()-t0:.1f}s)", flush=True)
        del inf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # --- CLASSIFICATION ---
    clf_models = [
        ("B0", None),
        ("M1", str(REPO_ROOT / "results/runs/m1_clf/step-05000.pt")),
        ("M1+QueryMask15", str(REPO_ROOT / "results/runs/m1_qmask_clf/step-05000.pt")),
        ("M1+CCMM", str(REPO_ROOT / "results/runs/m1c_clf/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_clf/step-05000.pt")),
    ]
    print("\n================ NON-MCAR ASYM SHIFT: CLASSIFICATION (25 TabArena, 5-fold) ================", flush=True)
    for mname, ckpt in clf_models:
        t0 = time.time()
        inf = build_inferencer("clf", ckpt, device=device, n_estimators=4)
        results["classification"][mname] = {}
        for reg in regimes:
            per = []
            for idx_ds, it in enumerate(clf_items):
                X_raw, y_raw, name = it.X, it.y, it.name
                X_m = clf_masks[reg][idx_ds]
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
            results["classification"][mname][reg] = {
                "mean_auc": float(np.mean([p["auc"] for p in per])),
                "mean_logloss": float(np.mean([p["logloss"] for p in per])),
                "mean_brier": float(np.mean([p["brier"] for p in per])),
                "per_dataset": per,
            }
        if mname == "B0":
            per = []
            for idx_ds, it in enumerate(clf_items):
                X_raw, y_raw, name = it.X, it.y, it.name
                X_m_te = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
                X_m_tr = inject_stress(X_raw, "mcar_50", seed=1042 + idx_ds * 17)
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                n_c = len(np.unique(y_raw))
                aucs, lls, brs = [], [], []
                for tr_idx, te_idx in skf.split(np.zeros(len(y_raw)), y_raw):
                    proba = inf.predict_proba(_pos_idx(X_m_tr, tr_idx), y_raw[tr_idx], _pos_idx(X_m_te, te_idx))
                    proba = np.clip(proba, 1e-7, 1.0 - 1e-7)
                    proba = proba / proba.sum(axis=1, keepdims=True)
                    y_te = y_raw[te_idx]
                    auc = roc_auc_score(y_te, proba[:, 1]) if n_c == 2 else roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
                    aucs.append(float(auc))
                    lls.append(float(log_loss(y_te, proba, labels=list(range(n_c)))))
                    brs.append(multiclass_brier(y_te, proba))
                per.append({"name": name, "auc": float(np.mean(aucs)), "logloss": float(np.mean(lls)), "brier": float(np.mean(brs))})
            results["classification"]["B0_ctxdrop50_mcar50"] = {
                "mean_auc": float(np.mean([p["auc"] for p in per])),
                "mean_logloss": float(np.mean([p["logloss"] for p in per])),
                "mean_brier": float(np.mean([p["brier"] for p in per])),
                "per_dataset": per,
            }
            print(f"  [B0 ctx_drop50 sanity on mcar_50] clf AUC={results['classification']['B0_ctxdrop50_mcar50']['mean_auc']:.4f} LL={results['classification']['B0_ctxdrop50_mcar50']['mean_logloss']:.4f}", flush=True)
        print(f"  [{mname:15s}] " + ", ".join(f"{r}:AUC={results['classification'][mname][r]['mean_auc']:.4f}/LL={results['classification'][mname][r]['mean_logloss']:.4f}" for r in regimes) + f" ({time.time()-t0:.1f}s)", flush=True)
        del inf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary stats vs B0 for M1+QueryMask15, M1+CCMM, M3, M1
    summary = {"regression": {}, "classification": {}}
    print("\n================ PAIRED WILCOXON VS B0 ================", flush=True)
    for reg in regimes:
        b0_r = [p["nrmse"] for p in results["regression"]["B0"][reg]["per_dataset"]]
        summary["regression"][reg] = {}
        print(f"\n[REG {reg}] B0={np.mean(b0_r):.4f}", flush=True)
        for mname, _ in reg_models[1:]:
            mv = [p["nrmse"] for p in results["regression"][mname][reg]["per_dataset"]]
            p = safe_wilcoxon(mv, b0_r)
            ci = paired_ci_boot(mv, b0_r)
            summary["regression"][reg][mname] = {"mean": float(np.mean(mv)), "delta_vs_b0": float(np.mean(mv) - np.mean(b0_r)), "p": p, "ci95": ci}
            print(f"  {mname:15s}: {np.mean(mv):.4f} ({np.mean(mv)-np.mean(b0_r):+.4f}, CI={ci[0]:+.4f}..{ci[1]:+.4f}, p={p:.4f})", flush=True)

        b0_c_a = [p["auc"] for p in results["classification"]["B0"][reg]["per_dataset"]]
        b0_c_l = [p["logloss"] for p in results["classification"]["B0"][reg]["per_dataset"]]
        b0_c_b = [p["brier"] for p in results["classification"]["B0"][reg]["per_dataset"]]
        summary["classification"][reg] = {}
        print(f"[CLF {reg}] B0 AUC={np.mean(b0_c_a):.4f} LL={np.mean(b0_c_l):.4f} Brier={np.mean(b0_c_b):.4f}", flush=True)
        for mname, _ in clf_models[1:]:
            ma = [p["auc"] for p in results["classification"][mname][reg]["per_dataset"]]
            ml = [p["logloss"] for p in results["classification"][mname][reg]["per_dataset"]]
            mb = [p["brier"] for p in results["classification"][mname][reg]["per_dataset"]]
            pa, pl, pb = safe_wilcoxon(ma, b0_c_a), safe_wilcoxon(ml, b0_c_l), safe_wilcoxon(mb, b0_c_b)
            summary["classification"][reg][mname] = {
                "auc": float(np.mean(ma)), "d_auc": float(np.mean(ma) - np.mean(b0_c_a)), "p_auc": pa,
                "ll": float(np.mean(ml)), "d_ll": float(np.mean(ml) - np.mean(b0_c_l)), "p_ll": pl,
                "brier": float(np.mean(mb)), "d_brier": float(np.mean(mb) - np.mean(b0_c_b)), "p_brier": pb,
            }
            print(f"  {mname:15s}: AUC={np.mean(ma):.4f}({np.mean(ma)-np.mean(b0_c_a):+.4f},p={pa:.4f}) LL={np.mean(ml):.4f}({np.mean(ml)-np.mean(b0_c_l):+.4f},p={pl:.4f}) Brier={np.mean(mb):.4f}(p={pb:.4f})", flush=True)

    results["summary_vs_b0"] = summary
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
