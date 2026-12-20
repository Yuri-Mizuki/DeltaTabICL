"""Evaluate zero-shot CCMM imputation (M3 / M4) against strong classical imputation baselines:
  - Mean Imputation (standardized 0.0)
  - KNNImputer (k=5)
  - IterativeImputer (MICE / BayesianRidge)
  - MissForest (IterativeImputer + ExtraTreesRegressor)

Runs on BOTH:
  1. `suite_4`: The exact 4 OpenML numeric datasets from `eval_miss.py` (exact seed & protocol match)
  2. `suite_11`: All 11 TabArena regression datasets from `benchmark_cache/tabarena_reg_n11_r1000_s42.pkl`

Outputs:
  - results/eval_imputation_baselines.json
  - results/summary_imputation.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import (  # noqa: E402
    load_eval_suite,
    load_pickle_compat,
    numeric_matrix,
    resolve_repo_path,
)
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def _standardize_pair(X_tr: np.ndarray, X_te: np.ndarray):
    """Exact same train-fit standardization + [-4, 4] clip as `MissTabICLInferencer.impute_numeric_standardized`."""
    mean = np.nanmean(X_tr, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(X_tr, axis=0, keepdims=True) + 1e-6
    std = np.where(np.isfinite(std), std, 1.0)
    X_tr_s = np.clip((X_tr - mean) / std, -4.0, 4.0).astype(np.float32)
    X_te_s = np.clip((X_te - mean) / std, -4.0, 4.0).astype(np.float32)
    return X_tr_s, X_te_s


def _eval_sklearn_imputer(imputer, X_tr_s: np.ndarray, X_te_s: np.ndarray, test_mask: np.ndarray):
    X_te_masked = X_te_s.copy()
    X_te_masked[test_mask] = np.nan
    # Only evaluate on cells whose ground-truth value is finite (handles any native NaNs in raw datasets)
    eval_mask = test_mask & np.isfinite(X_te_s)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imputer.fit(X_tr_s)
        X_imp = imputer.transform(X_te_masked)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diff = X_imp[eval_mask] - X_te_s[eval_mask]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return rmse, elapsed_ms


def _eval_ccmm_imputer(inferencer: MissTabICLInferencer, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, test_mask: np.ndarray):
    X_tr_s, X_te_s = _standardize_pair(X_tr, X_te)
    eval_mask = test_mask & np.isfinite(X_te_s)
    X_te_masked = X_te_s.copy()
    X_te_masked[test_mask] = np.nan
    X_all = np.concatenate([X_tr_s, X_te_masked], axis=0)

    from sklearn.preprocessing import LabelEncoder

    if inferencer.task == "clf":
        y_tr_num = LabelEncoder().fit_transform(y_tr).astype(np.float32)
    else:
        y_tr_raw = np.asarray(y_tr, dtype=np.float32)
        y_tr_num = (y_tr_raw - y_tr_raw.mean()) / (y_tr_raw.std() + 1e-12)

    if inferencer.device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        Xt = torch.from_numpy(X_all).unsqueeze(0).to(inferencer.device)
        yt = torch.from_numpy(y_tr_num).unsqueeze(0).to(inferencer.device)
        X_recon = inferencer.model.impute(Xt, yt)[0, len(X_tr_s) :].float().cpu().numpy()
    if inferencer.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    diff = X_recon[eval_mask] - X_te_s[eval_mask]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return rmse, elapsed_ms


def run_suite(name: str, items: list[dict], inferencers: dict[str, MissTabICLInferencer], seed: int = 42):
    print(f"\n=== Imputation Suite: {name} ({len(items)} datasets, 30% MCAR on test rows) ===", flush=True)
    rng = np.random.default_rng(seed)
    methods = ["mean", "knn5", "mice", "missforest"] + list(inferencers.keys())
    per_method: dict[str, list[dict]] = {m: [] for m in methods}

    for it in items:
        X = np.asarray(it["X"], dtype=np.float32)
        # Drop any column that is 100% NaN in train split
        n = len(it["y"])
        tr_n = int(n * 0.7)
        valid_cols = np.isfinite(X[:tr_n]).any(axis=0)
        X = X[:, valid_cols]
        y_med = (it["y"] >= np.median(it["y"])).astype(np.int64)
        X_tr, X_te = X[:tr_n], X[tr_n:]
        y_tr = y_med[:tr_n]
        mask = rng.random(X_te.shape) < 0.30
        if not (mask & np.isfinite(X_te)).any():
            continue

        X_tr_s, X_te_s = _standardize_pair(X_tr, X_te)
        eval_mask = mask & np.isfinite(X_te_s)

        # 1. Mean (0.0 in standardized space)
        t0 = time.perf_counter()
        mean_rmse = float(np.sqrt(np.mean((0.0 - X_te_s[eval_mask]) ** 2)))
        mean_ms = (time.perf_counter() - t0) * 1000.0
        per_method["mean"].append({"name": it["name"], "rmse": mean_rmse, "ms": mean_ms})

        # 2. KNN (k=5)
        knn_rmse, knn_ms = _eval_sklearn_imputer(KNNImputer(n_neighbors=5), X_tr_s, X_te_s, mask)
        per_method["knn5"].append({"name": it["name"], "rmse": knn_rmse, "ms": knn_ms})

        # 3. MICE (IterativeImputer with BayesianRidge, clipped to standardized [-4, 4] range)
        n_near = min(20, X_tr_s.shape[1] - 1) if X_tr_s.shape[1] > 1 else None
        mice_rmse, mice_ms = _eval_sklearn_imputer(
            IterativeImputer(
                max_iter=10,
                n_nearest_features=n_near,
                min_value=-4.0,
                max_value=4.0,
                random_state=seed,
                sample_posterior=False,
            ),
            X_tr_s,
            X_te_s,
            mask,
        )
        per_method["mice"].append({"name": it["name"], "rmse": mice_rmse, "ms": mice_ms})

        # 4. MissForest (IterativeImputer + ExtraTreesRegressor, bounded to [-4, 4])
        mf_rmse, mf_ms = _eval_sklearn_imputer(
            IterativeImputer(
                estimator=ExtraTreesRegressor(n_estimators=10, max_depth=10, random_state=seed, n_jobs=4),
                max_iter=5,
                n_nearest_features=n_near,
                min_value=-4.0,
                max_value=4.0,
                random_state=seed,
            ),
            X_tr_s,
            X_te_s,
            mask,
        )
        per_method["missforest"].append({"name": it["name"], "rmse": mf_rmse, "ms": mf_ms})

        # 5. OmniTabICL CCMM models (M3 / M4)
        for m_name, inf in inferencers.items():
            rmse, ms = _eval_ccmm_imputer(inf, X_tr, y_tr, X_te, mask)
            per_method[m_name].append({"name": it["name"], "rmse": rmse, "ms": ms})

        print(
            f"  {it['name']:32s} | Mean={mean_rmse:.4f} | KNN={knn_rmse:.4f} | "
            f"MICE={mice_rmse:.4f} | MF={mf_rmse:.4f} | "
            + " | ".join(f"{k}={per_method[k][-1]['rmse']:.4f}" for k in inferencers),
            flush=True,
        )

    summary = {}
    base_mean = float(np.mean([p["rmse"] for p in per_method["mean"]]))
    for m in methods:
        mean_rmse = float(np.mean([p["rmse"] for p in per_method[m]]))
        mean_ms = float(np.mean([p["ms"] for p in per_method[m]]))
        rel_gain = (mean_rmse - base_mean) / base_mean * 100.0
        summary[m] = {
            "mean_rmse": mean_rmse,
            "rel_vs_mean_pct": rel_gain,
            "mean_ms": mean_ms,
            "per_dataset": per_method[m],
        }
    return summary


def format_markdown(all_res: dict) -> str:
    labels = {
        "mean": "Mean Imputation",
        "knn5": "KNNImputer (k=5)",
        "mice": "IterativeImputer (MICE)",
        "missforest": "MissForest (ExtraTrees)",
        "m3_clf": "OmniTabICL M3 (CCMM, zero-shot)",
        "m4_clf": "OmniTabICL M4 (+Fourier, zero-shot)",
    }
    lines = ["# Zero-Shot Imputation Benchmark (30% MCAR, Standardized RMSE ↓)\n"]
    for suite_key, suite_title in [
        ("suite_4", "4 OpenML Numeric Datasets (exact `eval_miss.py` protocol)"),
        ("suite_11", "11 TabArena Regression Datasets (numeric features, full suite)"),
    ]:
        if suite_key not in all_res:
            continue
        lines.append(f"## {suite_title}\n")
        lines.append("| Method | Mean RMSE (↓) | vs Mean (%) | Avg Time / Table (ms) |")
        lines.append("|---|---:|---:|---:|")
        for m_key, m_res in all_res[suite_key].items():
            lines.append(
                f"| {labels.get(m_key, m_key)} | {m_res['mean_rmse']:.4f} | "
                f"{m_res['rel_vs_mean_pct']:+.1f}% | {m_res['mean_ms']:.1f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    inferencers = {}
    for tag, ckpt in [
        ("m3_clf", RES_DIR / "runs" / "m3_clf" / "step-05000.pt"),
        ("m4_clf", RES_DIR / "runs" / "m4_clf" / "step-05000.pt"),
    ]:
        model, _ = MissTabICL.load_delta(str(ckpt), device=args.device)
        inferencers[tag] = MissTabICLInferencer(model, n_estimators=1, device=args.device, seed=args.seed)

    # Warmup GPU once so timing is clean
    _dummy_x = np.random.randn(64, 8).astype(np.float32)
    _dummy_y = (np.arange(64) % 2).astype(np.int64)
    _dummy_m = np.zeros((32, 8), dtype=bool)
    _dummy_m[0, 0] = True
    for inf in inferencers.values():
        _eval_ccmm_imputer(inf, _dummy_x[:32], _dummy_y[:32], _dummy_x[32:], _dummy_m)

    # Suite 1: exact 4 OpenML datasets from eval_miss.py
    reg_raw_4 = load_eval_suite(task="reg", max_rows=1000, seed=42)
    items_4 = [{"name": it.name, "X": numeric_matrix(it.X), "y": np.asarray(it.y, dtype=np.float32)} for it in reg_raw_4]

    # Suite 2: full 11 TabArena regression datasets (genuine numeric columns only, avoiding OHE explosion)
    import pandas as pd

    man = json.loads((RES_DIR / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
    reg_raw_11 = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    items_11 = []
    for it in reg_raw_11:
        if isinstance(it.X, pd.DataFrame):
            X_num = it.X.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
        else:
            X_num = np.asarray(it.X, dtype=np.float32)
        items_11.append({"name": it.name, "X": X_num, "y": np.asarray(it.y, dtype=np.float32)})

    all_res = {
        "suite_4": run_suite("suite_4", items_4, inferencers, seed=args.seed),
        "suite_11": run_suite("suite_11", items_11, inferencers, seed=args.seed),
    }

    out_json = RES_DIR / "eval_imputation_baselines.json"
    out_md = RES_DIR / "summary_imputation.md"
    out_json.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_markdown(all_res)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
