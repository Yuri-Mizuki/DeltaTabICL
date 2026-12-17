# Zero-Shot Imputation Benchmark (30% MCAR, Standardized RMSE ↓)

## 4 OpenML Numeric Datasets (exact `eval_miss.py` protocol)

| Method | Mean RMSE (↓) | vs Mean (%) | Avg Time / Table (ms) |
|---|---:|---:|---:|
| Mean Imputation | 0.8582 | +0.0% | 0.1 |
| KNNImputer (k=5) | 0.6407 | -25.3% | 24.7 |
| IterativeImputer (MICE) | 1.0197 | +18.8% | 51.6 |
| MissForest (ExtraTrees) | 0.6613 | -22.9% | 729.9 |
| OmniTabICL M3 (CCMM, zero-shot) | 0.7611 | -11.3% | 40.8 |
| OmniTabICL M4 (+Fourier, zero-shot) | 0.7430 | -13.4% | 40.7 |

## 11 TabArena Regression Datasets (numeric features, full suite)

| Method | Mean RMSE (↓) | vs Mean (%) | Avg Time / Table (ms) |
|---|---:|---:|---:|
| Mean Imputation | 0.9476 | +0.0% | 0.0 |
| KNNImputer (k=5) | 0.6921 | -27.0% | 11.3 |
| IterativeImputer (MICE) | 0.8219 | -13.3% | 14.5 |
| MissForest (ExtraTrees) | 0.7251 | -23.5% | 249.0 |
| OmniTabICL M3 (CCMM, zero-shot) | 0.8696 | -8.2% | 28.8 |
| OmniTabICL M4 (+Fourier, zero-shot) | 0.8455 | -10.8% | 27.4 |
