# Large-Table Generalization (6,000 rows, 3-fold CV, zero retraining)

## 3 Large Regression Datasets (`elevators`, `pol`, `puma8NH`, Mean nRMSE ↓)

| Model | Clean | MCAR 30% | MNAR Inform. 30% |
|---|---:|---:|---:|
| Official TabICLv2 (B0) | 0.3175 | 0.6153 | 0.5804 |
| OmniTabICL M1 (5k) | 0.3180 (+0.0005) | 0.6055 (-0.0098) | 0.5746 (-0.0058) |
| OmniTabICL M4 (+Fourier, 5k) | 0.3207 (+0.0032) | 0.6094 (-0.0058) | 0.5843 (+0.0039) |
| LightGBM Native NaN | 0.3799 (+0.0624) | 0.6613 (+0.0460) | 0.6207 (+0.0403) |

## 3 Large Classification Datasets (`electricity`, `adult`, `bank-marketing`, Mean ROC-AUC ↑)

| Model | Clean | MCAR 30% | MNAR Inform. 30% |
|---|---:|---:|---:|
| Official TabICLv2 (B0) | 0.9237 | 0.8669 | 0.9822 |
| OmniTabICL M3 (+CCMM, 5k) | 0.9227 (-0.0010) | 0.8685 (+0.0016) | 0.9812 (-0.0010) |
| LightGBM Native NaN | 0.9152 (-0.0085) | 0.8608 (-0.0061) | 0.9808 (-0.0014) |
