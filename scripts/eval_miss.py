"""Fast unified evaluation for MissTabICL checkpoints across all 5 missingness regimes + Imputation.

Evaluates a saved delta checkpoint (`--ckpt results/runs/<name>/step-XXXXX.pt`) or `--official`
using the exact same datasets, folds, and missingness seeds as `probe_missingness.py`.

Usage:
    D:/miniconda3/envs/tabmod/python.exe eval_miss.py --ckpt results/runs/smoke_m3/step-00100.pt --task clf
    D:/miniconda3/envs/tabmod/python.exe eval_miss.py --official --task clf
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import (  # noqa: E402
    load_eval_frames_clf,
    load_eval_suite,
    load_pickle_compat,
    numeric_matrix,
    resolve_repo_path,
)
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from probe_missingness import _pos_idx, inject_missingness  # noqa: E402


def eval_clf(inferencer: MissTabICLInferencer, items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        for idx_ds, it in enumerate(items):
            X_m, rate = inject_missingness(it.X, it.y, reg, seed=seed + idx_ds * 17)
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            aucs, baccs = [], []
            for tr_idx, te_idx in skf.split(np.zeros(len(it.y)), it.y):
                X_tr, X_te = _pos_idx(X_m, tr_idx), _pos_idx(X_m, te_idx)
                y_tr, y_te = it.y[tr_idx], it.y[te_idx]
                proba = inferencer.predict_proba(X_tr, y_tr, X_te)
                n_c = len(np.unique(y_te))
                proba = proba[:, :n_c]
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
        print(f"  [clf] {reg:20s} AUC={out[reg]['mean_auc']:.4f} bACC={out[reg]['mean_bacc']:.4f}", flush=True)
    return out


def eval_reg(inferencer: MissTabICLInferencer, items, regimes, folds: int = 5, seed: int = 42):
    out = {}
    for reg in regimes:
        per = []
        for idx_ds, it in enumerate(items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m, _ = inject_missingness(X_raw, y_raw, reg, seed=seed + idx_ds * 17)
            kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
            nrmses = []
            for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
                pred = inferencer.predict(_pos_idx(X_m, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        out[reg] = {
            "mean_nrmse": float(np.nanmean([p["nrmse"] for p in per])),
            "per_dataset": per,
        }
        print(f"  [reg] {reg:20s} nRMSE={out[reg]['mean_nrmse']:.4f}", flush=True)
    return out


def eval_imputation(inferencer: MissTabICLInferencer, reg_items, seed: int = 42):
    """Evaluate zero-shot numeric imputation RMSE on 4 OpenML datasets (30% MCAR on test rows)."""
    if inferencer.model.ccmm_head is None:
        return None
    per = []
    rng = np.random.default_rng(seed)
    for it in reg_items:
        X = it["X"]
        # Use pseudo-binary target if model is clf (median split), else real y
        y = (it["y"] >= np.median(it["y"])).astype(np.int64) if inferencer.task == "clf" else it["y"]
        n = len(y)
        tr_n = int(n * 0.7)
        X_tr, X_te = X[:tr_n], X[tr_n:]
        y_tr = y[:tr_n]
        mask = rng.random(X_te.shape) < 0.30
        ccmm_rmse, mean_rmse = inferencer.impute_numeric_standardized(X_tr, y_tr, X_te, mask)
        per.append({"name": it["name"], "ccmm_rmse": ccmm_rmse, "mean_rmse": mean_rmse})
    res = {
        "mean_ccmm_rmse": float(np.mean([p["ccmm_rmse"] for p in per])),
        "mean_baseline_rmse": float(np.mean([p["mean_rmse"] for p in per])),
        "per_dataset": per,
    }
    print(
        f"  [impute 30% MCAR] CCMM RMSE={res['mean_ccmm_rmse']:.4f} vs Mean-Impute={res['mean_baseline_rmse']:.4f}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="Path to saved delta .pt checkpoint")
    ap.add_argument("--official", action="store_true", help="Evaluate frozen official TabICLv2 via MissTabICL wrapper")
    ap.add_argument("--task", choices=["clf", "reg"], default="clf")
    ap.add_argument("--suite", choices=["fast", "full"], default="fast", help="fast=9clf/4reg cached; full=30+ TabArena benchmark_cache")
    ap.add_argument("--n_estimators", type=int, default=4)
    ap.add_argument("--self_impute_alpha", type=float, default=0.0, help="CCMM 2-Pass Test-Time Self-Imputation blend weight (0=off, e.g. 0.7 or 1.0)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    if args.official:
        cfg = MissTabICLConfig(task=args.task, use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
        model = MissTabICL.from_official(cfg, device=args.device)
        tag = f"official_{args.task}"
    else:
        assert args.ckpt, "Provide --ckpt or --official"
        model, _ = MissTabICL.load_delta(args.ckpt, device=args.device)
        args.task = model.cfg.task
        tag = Path(args.ckpt).parent.name + "_" + Path(args.ckpt).stem

    if args.self_impute_alpha > 0.0:
        tag = f"{tag}_si{int(round(args.self_impute_alpha * 10))}"

    inferencer = MissTabICLInferencer(
        model,
        n_estimators=args.n_estimators,
        self_impute_alpha=args.self_impute_alpha,
        device=args.device,
        seed=args.seed,
    )
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]

    reg_raw = load_eval_suite(task="reg", max_rows=1000, seed=42)
    reg_items = [
        {"name": it.name, "X": numeric_matrix(it.X), "y": np.asarray(it.y, dtype=np.float32)}
        for it in reg_raw
    ]

    print(f"=== Evaluating {tag} (task={args.task}, suite={args.suite}, n_estimators={args.n_estimators}) ===")
    if args.suite == "full":
        man = json.loads((REPO_ROOT / "results" / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
        suite_path = resolve_repo_path(man["clf_path"] if args.task == "clf" else man["reg_path"])
        suite_items = load_pickle_compat(suite_path)
        main_res = eval_clf(inferencer, suite_items, regimes, folds=args.folds, seed=args.seed) if args.task == "clf" else eval_reg(inferencer, suite_items, regimes, folds=args.folds, seed=args.seed)
    elif args.task == "clf":
        clf_items = load_eval_frames_clf(max_rows=1000, seed=42)
        main_res = eval_clf(inferencer, clf_items, regimes, folds=args.folds, seed=args.seed)
    else:
        main_res = eval_reg(inferencer, reg_items, regimes, folds=args.folds, seed=args.seed)

    imp_res = eval_imputation(inferencer, reg_items, seed=args.seed)
    payload = {
        "tag": tag,
        "task": args.task,
        "suite": args.suite,
        "miss_cfg": model.cfg.to_dict(),
        "results": main_res,
        "imputation": imp_res,
    }

    si_tag = f"_si{int(round(args.self_impute_alpha * 10))}" if args.self_impute_alpha > 0.0 else ""
    suffix = f"_{args.suite}" if args.suite == "full" else ""
    out_path = Path(args.out) if args.out else (
        Path(args.ckpt).parent / f"eval_{Path(args.ckpt).stem}{si_tag}{suffix}.json"
        if args.ckpt
        else REPO_ROOT / "results" / f"eval_{tag}{suffix}.json"
    )
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
