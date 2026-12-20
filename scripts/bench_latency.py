"""Benchmark inference latency (ms), GPU peak VRAM (MB), and delta checkpoint size (MB)
on RTX 4060 (strict FP32) across Official TabICLv2 (B0), OmniTabICL M1-M4, S1 (MiniLM Col-Only),
and GBDT baselines (XGBoost, LightGBM, CatBoost).

Outputs:
  - results/bench_latency.json
  - results/summary_latency.md
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from deltatabicl.semantic import FrozenTextEncoder  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def _make_synthetic_table(n_rows: int, n_cols: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    mask = rng.random(X.shape) < 0.30
    X[mask] = np.nan
    cols = [f"feature_metric_{j}_value" for j in range(n_cols)]
    df = pd.DataFrame(X, columns=cols)
    # Binary target correlated with first 3 cols
    logits = np.nan_to_num(X[:, : min(3, n_cols)], nan=0.0).sum(axis=1)
    y = (logits > np.median(logits)).astype(np.int64)
    split = int(n_rows * 0.8)
    return df.iloc[:split].reset_index(drop=True), y[:split], df.iloc[split:].reset_index(drop=True)


def _bench_neural(label: str, model: MissTabICL, n_estimators: int, shapes: list[tuple[int, int]], device: str, text_encoder=None, warmup: int = 2, repeats: int = 5):
    inf = MissTabICLInferencer(model, n_estimators=n_estimators, device=device, text_encoder=text_encoder, seed=42)
    out = {}
    for n_rows, n_cols in shapes:
        X_tr, y_tr, X_te = _make_synthetic_table(n_rows, n_cols)
        # Warmup
        for _ in range(warmup):
            inf.predict_proba(X_tr, y_tr, X_te)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeats):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            inf.predict_proba(X_tr, y_tr, X_te)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.startswith("cuda") else 0.0
        key = f"{n_rows}x{n_cols}"
        out[key] = {
            "median_ms": float(np.median(times)),
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "peak_vram_mb": peak_mb,
        }
        print(
            f"  [{label:26s} | E={n_estimators}] {key:8s}: {out[key]['median_ms']:7.1f} ms "
            f"(±{out[key]['std_ms']:.1f}) | VRAM={peak_mb:6.1f} MB",
            flush=True,
        )
    return out


def _bench_gbdt(algo: str, shapes: list[tuple[int, int]], warmup: int = 1, repeats: int = 5):
    import xgboost as xgb
    import lightgbm as lgb
    from catboost import CatBoostClassifier

    out = {}
    for n_rows, n_cols in shapes:
        X_tr_df, y_tr, X_te_df = _make_synthetic_table(n_rows, n_cols)
        X_tr = X_tr_df.to_numpy(dtype=np.float32)
        X_te = X_te_df.to_numpy(dtype=np.float32)

        def _fit_pred():
            if algo == "xgboost":
                m = xgb.XGBClassifier(
                    n_estimators=200, max_depth=6, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                    random_state=42, n_jobs=4, tree_method="hist",
                )
            elif algo == "lightgbm":
                m = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=6, num_leaves=31, learning_rate=0.05,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    random_state=42, n_jobs=4, verbose=-1,
                )
            else:
                m = CatBoostClassifier(
                    iterations=200, depth=6, learning_rate=0.05,
                    loss_function="Logloss", random_seed=42, thread_count=4,
                    verbose=0, allow_writing_files=False,
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X_tr, y_tr)
                m.predict_proba(X_te)

        for _ in range(warmup):
            _fit_pred()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _fit_pred()
            times.append((time.perf_counter() - t0) * 1000.0)
        key = f"{n_rows}x{n_cols}"
        out[key] = {
            "median_ms": float(np.median(times)),
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "peak_vram_mb": 0.0,
        }
        print(f"  [{algo:26s} | CPU] {key:8s}: {out[key]['median_ms']:7.1f} ms (±{out[key]['std_ms']:.1f})", flush=True)
    return out


def format_markdown(payload: dict, shapes: list[tuple[int, int]]) -> str:
    keys = [f"{r}x{c}" for r, c in shapes]
    lines = [
        f"# Inference Latency & Memory Benchmark ({payload['gpu']}, strict FP32, 30% MCAR)\n",
        "## Primary Comparison (`n_estimators=4` for ICL models; end-to-end fit+predict for GBDTs)\n",
        "| Model | Delta Size (MB) | " + " | ".join(f"{k} (ms)" for k in keys) + " | Peak VRAM (1000×50, MB) | Overhead vs B0 (1000×20) |",
        "|---|---:|" + "---:|" * len(keys) + "---:|---:|",
    ]
    b0_1000x20 = payload["models"]["Official TabICLv2 (B0) [E=4]"]["timings"]["1000x20"]["median_ms"]
    for name, info in payload["models"].items():
        if "[E=1]" in name:
            continue
        sz = f"{info['delta_mb']:.2f}" if info["delta_mb"] is not None else "0.00 (base)"
        ms_cells = [f"{info['timings'][k]['median_ms']:.1f}" for k in keys]
        vram = f"{info['timings'][keys[-1]]['peak_vram_mb']:.1f}" if info["timings"][keys[-1]]["peak_vram_mb"] > 0 else "CPU"
        if name.startswith("Official TabICLv2") or vram == "CPU":
            ov = "—"
        else:
            pct = (info["timings"]["1000x20"]["median_ms"] - b0_1000x20) / b0_1000x20 * 100.0
            ov = f"{pct:+.1f}%"
        lines.append(f"| {name} | {sz} | " + " | ".join(ms_cells) + f" | {vram} | {ov} |")

    lines.append("\n## Single-Forward (`n_estimators=1`) Comparison\n")
    lines.append("| Model | " + " | ".join(f"{k} (ms)" for k in keys) + " | Peak VRAM (1000×50, MB) |")
    lines.append("|---|" + "---:|" * len(keys) + "---:|")
    for name, info in payload["models"].items():
        if "[E=1]" not in name:
            continue
        ms_cells = [f"{info['timings'][k]['median_ms']:.1f}" for k in keys]
        vram = f"{info['timings'][keys[-1]]['peak_vram_mb']:.1f}"
        lines.append(f"| {name} | " + " | ".join(ms_cells) + f" | {vram} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    shapes = [(200, 10), (1000, 20), (1000, 50)]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device.startswith("cuda") else "CPU"
    print(f"=== Latency & VRAM Benchmark on {gpu_name} (strict FP32) ===", flush=True)

    results = {"gpu": gpu_name, "shapes": [f"{r}x{c}" for r, c in shapes], "models": {}}

    # 1. Official TabICLv2 (B0)
    cfg_b0 = MissTabICLConfig(task="clf", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
    m_b0 = MissTabICL.from_official(cfg_b0, device=args.device)
    results["models"]["Official TabICLv2 (B0) [E=4]"] = {
        "delta_mb": 0.0,
        "timings": _bench_neural("Official TabICLv2 (B0)", m_b0, 4, shapes, args.device, repeats=args.repeats),
    }
    results["models"]["Official TabICLv2 (B0) [E=1]"] = {
        "delta_mb": 0.0,
        "timings": _bench_neural("Official TabICLv2 (B0)", m_b0, 1, shapes, args.device, repeats=args.repeats),
    }
    del m_b0
    gc.collect()
    torch.cuda.empty_cache()

    # 2. M1 - M4
    ckpt_specs = [
        ("OmniTabICL M1 (LoRA+NaN)", RES_DIR / "runs" / "m1_clf" / "step-05000.pt", [4]),
        ("OmniTabICL M2 (+HierAttn)", RES_DIR / "runs" / "m2_clf" / "step-05000.pt", [4]),
        ("OmniTabICL M3 (+CCMM)", RES_DIR / "runs" / "m3_clf" / "step-05000.pt", [4, 1]),
        ("OmniTabICL M4 (+Fourier)", RES_DIR / "runs" / "m4_clf" / "step-05000.pt", [4]),
    ]
    for label, ckpt, est_list in ckpt_specs:
        sz_mb = ckpt.stat().st_size / (1024 ** 2)
        m, _ = MissTabICL.load_delta(str(ckpt), device=args.device)
        for e in est_list:
            results["models"][f"{label} [E={e}]"] = {
                "delta_mb": sz_mb,
                "timings": _bench_neural(label, m, e, shapes, args.device, repeats=args.repeats),
            }
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # 3. S1 (MiniLM Col-Only)
    s1_ckpt = RES_DIR / "runs" / "sem_col_only" / "step-00400.pt"
    s1_mb = s1_ckpt.stat().st_size / (1024 ** 2)
    m_s1, _ = MissTabICL.load_delta(str(s1_ckpt), device=args.device)
    enc = FrozenTextEncoder(model_name=m_s1.cfg.sem_model_name, device=args.device, cache_path=None)
    results["models"]["OmniTabICL S1 (+MiniLM Col) [E=4]"] = {
        "delta_mb": s1_mb,
        "timings": _bench_neural("OmniTabICL S1 (+MiniLM)", m_s1, 4, shapes, args.device, text_encoder=enc, repeats=args.repeats),
    }
    del m_s1, enc
    gc.collect()
    torch.cuda.empty_cache()

    # 4. GBDTs (CPU fit + predict)
    for algo, label in [
        ("xgboost", "XGBoost Native NaN (CPU fit+pred)"),
        ("lightgbm", "LightGBM Native NaN (CPU fit+pred)"),
        ("catboost", "CatBoost Native NaN (CPU fit+pred)"),
    ]:
        results["models"][label] = {
            "delta_mb": None,
            "timings": _bench_gbdt(algo, shapes, repeats=args.repeats),
        }

    out_json = RES_DIR / "bench_latency.json"
    out_md = RES_DIR / "summary_latency.md"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_markdown(results, shapes)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
