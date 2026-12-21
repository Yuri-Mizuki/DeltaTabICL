### Phase B: Held-Out Zero-Shot Semantic Benchmark (18 Unseen Datasets, ROC-AUC ↑)

| Model | Few-Shot 16 | Few-Shot 32 | Few-Shot 64 | FS-64 + MCAR 30% | Full-Shot (800) | Avg Few-Shot Δ vs B0 |
|---|---:|---:|---:|---:|---:|---:|
| Official TabICLv2 (B0) | 0.7207 | 0.7608 | 0.8128 | 0.7240 | 0.8843 | — |
| S1_ext_B0 | 0.7325 (+0.0117, p=0.0432, 15/0/3) | 0.7682 (+0.0074, p=0.1084, 12/0/6) | 0.8041 (-0.0087, p=0.2837, 13/0/5) | 0.7271 (+0.0030, p=0.7660, 11/0/7) | 0.8840 (-0.0003, p=0.1187, 4/6/8) | +0.0034 |

### Original 8 Held-Out TabArena Subset (ROC-AUC ↑)

| Model | Few-Shot 16 | Few-Shot 32 | Few-Shot 64 | FS-64 + MCAR 30% | Full-Shot (800) | Avg Few-Shot Δ vs B0 |
|---|---:|---:|---:|---:|---:|---:|
| Official TabICLv2 (B0) | 0.6383 | 0.6768 | 0.7233 | 0.6594 | 0.8274 | — |
| S1_ext_B0 | 0.6612 (+0.0229, p=0.0078, 8/0/0) | 0.6955 (+0.0187, p=0.1094, 5/0/3) | 0.7316 (+0.0083, p=0.3828, 5/0/3) | 0.6625 (+0.0031, p=0.8438, 5/0/3) | 0.8269 (-0.0005, p=0.8438, 4/1/3) | +0.0133 |
