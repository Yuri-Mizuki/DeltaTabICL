### End-to-End 'Impute-then-Predict' vs OmniTabICL (11 TabArena Regression Datasets, nRMSE ↓)

| Method | MCAR 30% | Block 30% | MNAR Censor | MNAR Inform. | Avg Missing Δ vs B0 | Extra Impute Overhead (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Official TabICLv2 (B0, Mean-Imp) | 0.6619 | 0.6464 | 0.6017 | 0.5473 | — | 0.0 |
| KNNImputer (k=5) + Official B0 | 0.6761 (+0.0143, p=0.067) | 0.6519 (+0.0055, p=0.147) | 0.7000 (+0.0983, p=<.001) | 0.5882 (+0.0409, p=0.032) | +0.0397 | 36.2 |
| IterativeImputer (MICE) + Official B0 | 0.6547 (-0.0071, p=0.147) | 0.6470 (+0.0005, p=0.638) | 0.6313 (+0.0296, p=0.032) | 0.5715 (+0.0242, p=0.067) | +0.0118 | 108.8 |
| MissForest (ExtraTrees) + Official B0 | 0.6435 (-0.0183, p=0.123) | 0.6505 (+0.0040, p=0.147) | 0.6470 (+0.0453, p=0.014) | 0.5858 (+0.0385, p=0.102) | +0.0174 | 1652.4 |
| OmniTabICL M1 (End-to-End, 1-Pass) | 0.6498 (-0.0121, p=0.002) | 0.6407 (-0.0058, p=0.002) | 0.5949 (-0.0069, p=<.001) | 0.5373 (-0.0100, p=0.007) | -0.0087 | 0.0 |
| OmniTabICL M4 (+Fourier, 1-Pass) | 0.6483 (-0.0136, p=0.007) | 0.6413 (-0.0052, p=0.024) | 0.5992 (-0.0026, p=0.413) | 0.5427 (-0.0046, p=0.638) | -0.0065 | 0.0 |
