# Inference Latency & Memory Benchmark (NVIDIA GeForce RTX 4060 Laptop GPU, strict FP32, 30% MCAR)

## Primary Comparison (`n_estimators=4` for ICL models; end-to-end fit+predict for GBDTs)

| Model | Delta Size (MB) | 200x10 (ms) | 1000x20 (ms) | 1000x50 (ms) | Peak VRAM (1000×50, MB) | Overhead vs B0 (1000×20) |
|---|---:|---:|---:|---:|---:|---:|
| Official TabICLv2 (B0) [E=4] | 0.00 | 152.9 | 298.5 | 534.8 | 388.2 | — |
| OmniTabICL M1 (LoRA+NaN) [E=4] | 2.73 | 185.5 | 322.4 | 603.4 | 490.5 | +8.0% |
| OmniTabICL M2 (+HierAttn) [E=4] | 2.74 | 216.3 | 387.7 | 745.2 | 637.3 | +29.9% |
| OmniTabICL M3 (+CCMM) [E=4] | 2.81 | 215.2 | 389.1 | 749.5 | 637.4 | +30.4% |
| OmniTabICL M4 (+Fourier) [E=4] | 2.86 | 214.5 | 395.5 | 748.9 | 636.5 | +32.5% |
| OmniTabICL S1 (+MiniLM Col) [E=4] | 3.57 | 221.5 | 460.0 | 900.2 | 1018.3 | +54.1% |
| XGBoost Native NaN (CPU fit+pred) | 0.00 (base) | 61.6 | 201.5 | 401.1 | CPU | — |
| LightGBM Native NaN (CPU fit+pred) | 0.00 (base) | 11.6 | 67.7 | 122.3 | CPU | — |
| CatBoost Native NaN (CPU fit+pred) | 0.00 (base) | 192.0 | 511.3 | 1113.9 | CPU | — |

## Single-Forward (`n_estimators=1`) Comparison

| Model | 200x10 (ms) | 1000x20 (ms) | 1000x50 (ms) | Peak VRAM (1000×50, MB) |
|---|---:|---:|---:|---:|
| Official TabICLv2 (B0) [E=1] | 41.8 | 60.4 | 100.4 | 388.2 |
| OmniTabICL M3 (+CCMM) [E=1] | 55.9 | 84.9 | 151.9 | 637.4 |
