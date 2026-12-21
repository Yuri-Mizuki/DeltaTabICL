"""Same-session unified latency & VRAM benchmark including actual offline merged-LoRA timing.
Evaluates B0, M1 (unmerged & merged), M1+CCMM (unmerged & merged), M2, M3, M4 on RTX 4060 Laptop GPU
(FP32, 30% MCAR, E=4, median of 5 runs).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import LoRALinear, MissTabICL, MissTabICLConfig  # noqa: E402


def merge_lora_inplace(model: MissTabICL) -> int:
    """Physically merge all LoRALinear and parametrized LoRAWeightParam (QKV) into base weights."""
    n_merged = 0
    # 1. Remove parametrized in_proj_weight (QKV LoRA) leaving merged weight
    for m in model.modules():
        if parametrize.is_parametrized(m, "in_proj_weight"):
            parametrize.remove_parametrizations(m, "in_proj_weight", leave_parametrized=True)
            n_merged += 1

    # 2. Replace LoRALinear modules with merged nn.Linear
    def _replace(parent: nn.Module):
        nonlocal n_merged
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                with torch.no_grad():
                    child.base.weight.data.add_((child.lora_B @ child.lora_A) * child.scaling)
                setattr(parent, name, child.base)
                n_merged += 1
            else:
                _replace(child)

    _replace(model)
    return n_merged


def bench_model(tag: str, ckpt: str | None, merge: bool = False):
    if ckpt is None:
        cfg = MissTabICLConfig(task="clf", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
        model = MissTabICL.from_official(cfg, device="cuda")
        delta_mb = 0.0
    else:
        model, _ = MissTabICL.load_delta(ckpt, device="cuda")
        delta_mb = Path(ckpt).stat().st_size / (1024 * 1024)
        if merge:
            n_m = merge_lora_inplace(model)
            assert n_m > 0, f"Expected merged LoRA layers for {tag}"

    inf = MissTabICLInferencer(model, n_estimators=4, device="cuda", seed=42)
    rng = np.random.default_rng(42)
    shapes = [(200, 10), (1000, 20), (1000, 50)]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lat = {}
    for n_rows, n_cols in shapes:
        X = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
        X[rng.random(X.shape) < 0.30] = np.nan
        y = (rng.random(n_rows) > 0.5).astype(np.int64)
        tr = int(n_rows * 0.8)
        inf.predict_proba(X[:tr], y[:tr], X[tr:])
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            inf.predict_proba(X[:tr], y[:tr], X[tr:])
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        lat[f"{n_rows}x{n_cols}"] = round(float(np.median(ts)), 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    del inf, model
    torch.cuda.empty_cache()
    return {"tag": tag, "delta_mb": round(delta_mb, 2), "lat": lat, "peak_vram_mb": peak_mb}


def main():
    R = REPO_ROOT / "results/runs"
    specs = [
        ("B0", None, False),
        ("M1_unmerged", str(R / "m1_clf/step-05000.pt"), False),
        ("M1_merged", str(R / "m1_clf/step-05000.pt"), True),
        ("M1c_unmerged", str(R / "m1c_clf/step-05000.pt"), False),
        ("M1c_merged", str(R / "m1c_clf/step-05000.pt"), True),
        ("M2_unmerged", str(R / "m2_clf/step-05000.pt"), False),
        ("M3_unmerged", str(R / "m3_clf/step-05000.pt"), False),
        ("M4_unmerged", str(R / "m4_clf/step-05000.pt"), False),
    ]
    rows = []
    for tag, ckpt, merge in specs:
        res = bench_model(tag, ckpt, merge=merge)
        rows.append(res)
    b0_1020 = rows[0]["lat"]["1000x20"]
    for r in rows:
        pct = (r["lat"]["1000x20"] / b0_1020 - 1.0) * 100.0
        r["vs_b0_1000x20_pct"] = round(pct, 1)
        print(
            f"{r['tag']:14s} | delta={r['delta_mb']:4.2f}MB | "
            f"200x10={r['lat']['200x10']:5.1f}ms | 1000x20={r['lat']['1000x20']:5.1f}ms | "
            f"1000x50={r['lat']['1000x50']:5.1f}ms | VRAM={r['peak_vram_mb']:5.1f}MB | vsB0={pct:+5.1f}%",
            flush=True,
        )
    out_p = REPO_ROOT / "results/bench_latency_unified.json"
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
