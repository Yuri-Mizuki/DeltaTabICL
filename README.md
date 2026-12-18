# OmniTabICL

**Weight-Compatible Continual Post-Training & Architectural Extensions for TabICLv2**

[English](README.md) | [中文说明](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Delta%20Weights-yellow.svg)](https://huggingface.co/Yuri-Mizuki/OmniTabICL)

> **OmniTabICL** upgrades official pretrained **TabICLv2 (28M)** into a **3-in-1 (Missingness-Aware + Zero-Shot Imputing + Schema-Semantic)** tabular foundation model via **strictly zero-initialized architectural branches** and **low-rank continual post-training (~2.5% trainable parameters across 84 LoRA layers, ~2.7–3.6 MB delta checkpoints)** — preserving **exact Step-0 equivalence** (`max_abs_diff < 2.3e-5`) while achieving:
> - **Phase A — Regression (11 TabArena datasets)**: Statistically significant gains across **all 4/4 missingness regimes (`p ≤ 0.007`)** (`M1` avg `-0.0087` nRMSE; `M4` Fourier MCAR **`0.6483`, `-0.0136, p=0.007`**), crushing XGBoost/LightGBM/CatBoost (`-0.048` to `-0.060` nRMSE) and outperforming `KNN/MICE/MissForest + Official B0` (`+0.012` to `+0.040` worse!).
> - **Phase A — Classification (25 TabArena datasets) & Imputation**: Statistically significant MCAR gain (`M3`: `0.7948, p = 0.030`), **-10.8% to -13.4% zero-shot imputation RMSE** vs Mean in 27–41 ms/table (**9–18× faster than MissForest**), and zero-retraining extrapolation to **6,000-row tables** (`M1` `-0.0098` MCAR nRMSE).
> - **Phase B — Schema Semantics (39 Meta-Train → 18 Strictly Unseen Held-Out datasets)**: Stacking a **0.69%-parameter** `all-MiniLM-L6-v2` column-name adapter with smooth Bayesian prior decay $w(N)=(1+(N/128)^2)^{-1}$ yields **`+0.0198` AUC (`p=0.0019`)** on `FS-64+MCAR30` (3-seed: `0.7422 ± 0.0015`) with **zero Full-Shot degradation (`-0.0002, p=0.70`, 3-seed std `0.0001`)**.

---

## Motivation: Two Smoking Guns in Official TabICLv2

Inspecting the official TabICLv2 codebase reveals why it degrades under missingness:

1. **Zero exposure to missingness during pretraining**: In TabICLv2's synthetic SCM generator (`prior/_graph_scm.py`), any generated table containing `NaN` is wiped to all zeros (`y = -100`). Across 35M pretraining tables, the backbone never observes a real missing value.
2. **Blind mean imputation at inference**: In `_sklearn/preprocessing.py`, numeric `NaN`s are silently replaced by `SimpleImputer(strategy="mean")` with no missingness indicator, destroying MNAR (Missing Not At Random) signals and leaving TabICLv2 unable to impute missing features.

---

## Architecture: Phase A (`MissTabICL`)

`OmniTabICL` Phase A synthesizes ideas from top open-source tabular foundation models (**NVIDIA Kumo**, **LimiX-2**, **Google TabFM**) around an original **3-Level Hierarchical Missingness-Aware Attention** mechanism — all injected strictly with zero initialization:

```mermaid
flowchart TB
    X["Raw Table X + Missingness Mask M"] --> B1["Block 1: Zero-Init NaN-Aware Cell Embed<br/>(Kumo 4-Family Prior + 84-Layer QKV/Out/FFN LoRA)"]
    X --> B4["Block 4 (Optional): Zero-Init Residual<br/>Fourier Spectral Embed (TabFM)"]
    B1 --> COL["TF_col (3 blocks)<br/>+ Level-1 Per-Head Missing Key Bias"]
    B4 --> COL
    COL --> ROW["TF_row (3 blocks)<br/>+ Level-2 Per-Head Missing Feature Bias<br/>+ Row Completeness Conditioning"]
    ROW --> B3["Block 3: CCMM Masked Reconstruction Head<br/>(LimiX-2 Dense Feature Supervision + Zero-Shot impute())"]
    ROW --> ICL["TF_icl (12 blocks)<br/>+ Level-3 Context-Row Completeness Attention Bias"]
    ICL --> PRED["Classification / Quantile Regression Head<br/>(+ Optional 2-Pass Self-Imputation)"]
```

| Module | Inspiration / Contribution | Key Mechanism |
|---|---|---|
| **Block 1** | NVIDIA Kumo Tabular | Pure-PyTorch port of 4 realistic missingness families (`MaskRandom`, `MaskStructured` [Rows/Block/ByTarget/Censoring], `MaskLatent`, `MaskNearEmpty`) + zero-init `NaN-aware` cell embedding + 84-layer LoRA (covering Attention `Q/K/V`, `out_proj`, and FFN; ~2.5% trainable params). |
| **Block 2** | **Original Core** | **3-Level Hierarchical Missingness-Aware Attention** (`TF_col → TF_row → TF_icl`) with per-head zero-init attention bias and row completeness statistics. |
| **Block 3** | LimiX-2 | **CCMM** masked feature reconstruction head attached to `tf_row.blocks[:-1]` cell tokens, providing dense feature supervision and unlocking **zero-shot missing value imputation** (`impute()`). |
| **Block 4** | Google TabFM | Zero-init **Residual Fourier / Spectral Cell Embedding** (`--use_fourier`) for high-resolution continuous feature representation & reconstruction. |

### Key Engineering Safeguards
- **Strict FP32 Inference & Post-Training**: Eliminates a severe `bf16` attention collapse observed on repeated mean-imputed values (even in official TabICLv2, e.g., `task363673 block_30: 0.7940 → 0.4417`), using only ~3.5–4.8 GB VRAM at `seq_len=1024, max_features=64`.
- **Categorical `-1` Preservation**: Numeric columns restore `NaN` after preprocessing while high-cardinality categorical columns preserve their `-1` ordinal code and still pass the full boolean `missing_mask` to the model.
- **Differential LR & Auto-Balanced Multi-Task Loss**: `1e-4` for LoRA adapters, `10×` (`1e-3`) for zero-init heads, with auto-balanced `ccmm_weight` (`0.10` for clf / `0.02` for reg).

---

## Experimental Results: Classification (5,000-Step RTX 4090 Cloud Ablations)

All 4 ablation arms (`M1 → M4`) were trained online on `graph_scm` (`5,000 steps`, `seq_len=1024`, `max_features=64`, `batch_size=32`, 84-layer QKV LoRA, strict FP32) and evaluated with 5-fold CV (`n_estimators=4`).

### 1. Full 25-Dataset TabArena v0.1 Benchmark (`--suite full`, ROC-AUC ↑, paired Wilcoxon `p`)

| Model | Clean (0% NaN) | MCAR 30% | Block 30% | MNAR Censor 30% | MNAR Informative 30% | Avg Missing Δ | Zero-Shot Impute RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---|
| **Official TabICLv2 (B0)** | **0.8378** | 0.7903 | **0.8010** | 0.7779 | 0.9726 | — | *Unsupported* (Mean: `0.8582`) |
| XGBoost Native NaN (B1) | 0.8112 (`p<.001`) | 0.7672 (`p<.001`) | 0.7740 (`p<.001`) | 0.7592 (`p=.001`) | 0.9672 (`p<.001`) | `-0.0185` | — |
| LightGBM Native NaN (B2) | 0.8110 (`p<.001`) | 0.7659 (`p<.001`) | 0.7743 (`p<.001`) | 0.7605 (`p=.002`) | 0.9663 (`p<.001`) | `-0.0187` | — |
| CatBoost Native NaN (B3) | 0.8184 (`p<.001`) | 0.7562 (`p<.001`) | 0.7798 (`p<.001`) | 0.7575 (`p<.001`) | 0.9686 (`p<.001`) | `-0.0199` | — |
| `M1` (Kumo + 84-Layer QKV LoRA) | 0.8371 (`p=.442`) | 0.7909 (`p=.210`) | 0.8007 (`p=.731`) | **0.7784** (`p=1.00`) | **0.9754** (`+0.0029`) | **`+0.0009`** | — |
| `M2` (+ 3-Level HierAttn) | 0.8371 (`p=.253`) | 0.7915 (`p=.113`) | 0.7993 (`p=.751`) | 0.7768 (`p=.731`) | 0.9752 (`+0.0027`) | `+0.0003` | — |
| **`M3` (+ LimiX-2 CCMM)** | 0.8364 (`p=.096`) | **0.7948 (`+0.0045, p=.030`)** | 0.8007 (`p=.791`) | 0.7770 (`p=.353`) | 0.9722 | `+0.0007` | `0.7611` (**-11.3%**) |
| **`M4` (+ TabFM Fourier)** | 0.8354 (`p=.148`) | 0.7927 (`p=.071`) | 0.7957 (`p=.339`) | 0.7776 (`p=.381`) | 0.9718 | `-0.0010` | **`0.7430` (-13.4%)** |

### 2. Low-Dimensional Information-Dense Subset (`--suite fast`, 9 datasets ≤10 cols, ROC-AUC ↑)

When every column carries non-redundant signal, missingness-awareness & CCMM shine even more clearly — both `M1` and `M3` beat Official TabICLv2 on **4/4 missingness regimes simultaneously**:

| Model (Step 5,000) | Clean | MCAR 30% | Block 30% | MNAR Censor 30% | MNAR Informative 30% | Avg Missing Δ |
|---|---:|---:|---:|---:|---:|---:|
| **Official TabICLv2 (B0)** | 0.8268 | 0.7729 | 0.7842 | 0.7651 | 0.9402 | — |
| `M1` (Kumo + QKV LoRA) | 0.8263 | 0.7777 (`+0.0048`) | **0.7864 (`+0.0022`)** | 0.7675 (`+0.0024`) | 0.9483 (`+0.0081`) | **`+0.0044`** (4/4 wins) |
| `M2` (+ 3-Level HierAttn) | **0.8271 (`+0.0003`)** | 0.7786 (`+0.0057`) | 0.7827 | 0.7674 (`+0.0022`) | **0.9486 (`+0.0083`)** | `+0.0037` |
| **`M3` (+ LimiX-2 CCMM)** | 0.8254 | **0.7833 (`+0.0104`)** | 0.7849 (`+0.0007`) | **0.7681 (`+0.0029`)** | 0.9418 (`+0.0015`) | `+0.0039` (4/4 wins) |
| `M4` (+ TabFM Fourier) | 0.8263 | 0.7809 (`+0.0080`) | 0.7802 | 0.7659 (`+0.0007`) | 0.9426 (`+0.0024`) | `+0.0018` |

### Key Scientific Takeaways
1. **Zero Clean-Table Catastrophic Forgetting**: Across all 25 datasets, none of `M1–M4` suffer statistically significant clean-table degradation (`p = 0.096–0.442`).
2. **CCMM Drives Both MCAR Prediction & Zero-Shot Imputation**: Adding CCMM (`M3`) produces a **statistically significant `+0.0045` (`p = 0.030`) MCAR gain** on all 25 datasets (`+0.0104` on low-dim tables) and cuts zero-shot imputation RMSE by **11.3%**.
3. **Fourier Spectral Encoding Specializes in Continuous Reconstruction**: Adding TabFM Fourier (`M4`) further pushes zero-shot continuous feature imputation RMSE down to **`0.7430` (-13.4% overall; -35.5% on `openml-abalone`, -12.9% on `openml-elevators`)**, while slightly trading off discrete classification boundaries.
4. **Monotonic 1,000 → 5,000-Step Scaling**: Checkpoint sweeps show smooth, non-overfitting gains all the way to 5,000 steps (e.g., `M3` MCAR `+0.0063 → +0.0104`, Impute RMSE `0.7798 → 0.7602`).

<p align="center">
  <img src="results/figures/fig1_missingness_clf_full.png" width="49%" alt="Full 25-Dataset Missingness Benchmark" />
  <img src="results/figures/fig2_imputation_rmse.png" width="49%" alt="Zero-Shot Imputation RMSE" />
</p>

### 3. Mechanistic Interpretability: What Did 3-Level HierAttn Learn?

Visualizing the learned zero-initialized `HierMissingBias` weights in `m3_clf` (5,000 steps) reveals spontaneous, interpretable per-head specialization across all three Transformer hierarchies (`TF_col`, strong negative missing-key bias in `TF_row` blocks 1–2, and context-row completeness downweighting in late `TF_icl` decision blocks):

<p align="center">
  <img src="results/figures/fig3_hier_attn_m3_clf.png" width="88%" alt="Learned 3-Level Hierarchical Missingness Attention Bias (5000 steps)" />
</p>

---

## Experimental Results: Regression (11 TabArena Datasets, 5,000-Step Ablation & Impute-then-Predict Control)

### 1. Full 11-Dataset Regression Benchmark (`--suite full`, Mean nRMSE ↓, paired Wilcoxon `p` vs B0)

| Model | Clean | MCAR 30% | Block 30% | MNAR Censor 30% | MNAR Inform. 30% | Avg Missing Δ |
|---|---:|---:|---:|---:|---:|---:|
| **Official TabICLv2 (B0)** | **0.4519** | 0.6619 | 0.6464 | 0.6017 | 0.5473 | — |
| XGBoost / LightGBM / CatBoost | 0.506 / 0.511 / 0.502 | 0.697 / 0.696 / 0.708 | 0.683 / 0.685 / 0.677 | 0.629 / 0.627 / 0.635 | 0.587 / 0.586 / 0.592 | `+0.034 ~ +0.039` |
| KNNImputer + Official B0 (2-Stage) | — | 0.6761 (`p=.067`) | 0.6519 (`p=.147`) | 0.7000 (`p<.001`) | 0.5882 (`p=.032`) | `+0.0397` (`+36 ms`) |
| MICE + Official B0 (2-Stage) | — | 0.6547 (`p=.147`) | 0.6470 (`p=.638`) | 0.6313 (`p=.032`) | 0.5715 (`p=.067`) | `+0.0118` (`+109 ms`) |
| MissForest + Official B0 (2-Stage) | — | **0.6435** (`p=.123`) | 0.6505 (`p=.147`) | 0.6470 (`p=.014`) | 0.5858 (`p=.102`) | `+0.0174` (`+1652 ms`) |
| **`M1` (End-to-End, 1-Pass)** | 0.4528 (`p=.175`) | **0.6498 (`p=.002`)** | **0.6407 (`p=.002`)** | **0.5949 (`p<.001`)** | **0.5373 (`p=.007`)** | **`-0.0087` (4/4 `p≤.007`)** |
| `M2` (+ 3-Level HierAttn) | 0.4525 (`p=.278`) | **0.6495 (`p=.003`)** | **0.6415 (`p=.002`)** | **0.5957 (`p=.002`)** | 0.5394 (`p=.054`) | `-0.0078` |
| `M3` (+ CCMM) | 0.4537 (`p=.175`) | **0.6490 (`p=.005`)** | 0.6441 (`p=.206`) | 0.6021 (`p=.700`) | 0.5437 (`p=.320`) | `-0.0046` |
| **`M4` (+ Fourier, 1-Pass)** | 0.4537 (`p=.700`) | **0.6483 (`p=.007`)** | **0.6413 (`p=.024`)** | 0.5992 (`p=.413`) | 0.5427 (`p=.638`) | `-0.0065` |

> **Why End-to-End Beats Impute-then-Predict**: Even though KNN/MissForest achieve lower pure-MCAR imputation RMSE, imputing first destroys informative missingness (MNAR/Block) and degrades overall downstream accuracy (`+0.0118` to `+0.0397` worse than doing nothing, +1.65s/fold for MissForest), whereas 1-pass `OmniTabICL M1` improves **4/4 regimes significantly (`p ≤ 0.007`)** at `0 ms` extra imputation cost. On **6,000-row large tables** (zero retraining), `M1` maintains `-0.0098` MCAR and `-0.0058` MNAR Informative gains over B0 (`-0.0558` vs LightGBM).

---

## Phase B: Zero-Shot Semantic Adapter (`OmniTabICL-Semantic`)

### Extended 18 Strictly Unseen OpenML Datasets (39 Meta-Train → 18 Held-Out, 3-Seed Stability)

With smooth Bayesian prior decay $w(N) = 1 / (1 + (N/128)^2)$ and log-uniform episodic sampling $N \in [16, 512]$:

| Model (Stacked on Phase A `m3_clf`) | Few-Shot 16 | Few-Shot 32 | FS-64 + MCAR 30% | Full-Shot (800) |
|---|---:|---:|---:|---:|
| **Official TabICLv2 (B0)** | 0.7207 | 0.7608 | 0.7240 | **0.8843** |
| Phase A (`m3_clf`) | 0.7104 (`-0.0103`) | 0.7547 (`-0.0061`) | 0.7418 (`+0.0178, p<.0001`, 18/0/0) | 0.8840 (`-0.0003, p=.64`) |
| **`S1_ext` (Col+Decay, s42)** | **0.7302 (`+0.0095`)** | **0.7686 (`+0.0078`)** | **0.7439 (`+0.0198, p=.0019`, 15/0/3)** | **0.8841 (`-0.0002, p=.70`)** |
| **`S1_ext` (3-seed mean ± std)** | `0.7281 ± 0.0019` | `0.7673 ± 0.0011` | **`0.7422 ± 0.0015`** | **`0.8840 ± 0.0001`** |

### Original 8 Held-Out TabArena Channel & Encoder Ablation

Official TabICLv2 discards all column names and maps categorical text to anonymous integers. Phase B injects a **strictly zero-initialized `SemanticAdapter` (~197K params, 0.69% of backbone)** into `ColEmbedding` using a frozen lightweight text encoder (`all-MiniLM-L6-v2` / `BAAI/bge-small-en-v1.5`), trained via **strictly disjoint cross-dataset episodic meta-training** (16 TabArena Meta-Train datasets → evaluated zero-shot on **8 completely unseen held-out TabArena datasets**, stacked directly on top of Phase A `m3_clf`):

| Model (Stacked on Phase A `m3_clf`) | Few-Shot 16 | Few-Shot 32 | Few-Shot 64 | FS-64 + MCAR 30% | Full-Shot (800) | Avg Δ vs B0 |
|---|---:|---:|---:|---:|---:|---:|
| **Official TabICLv2 (B0)** | 0.6383 | 0.6768 | 0.7233 | 0.6594 | **0.8274** | — |
| Phase A: `m3_clf` (5k, no semantics) | 0.6413 (`+0.0030`) | 0.6824 (`+0.0056`) | 0.7276 (`+0.0044`) | **0.6770 (`+0.0176`)** | 0.8262 (`-0.0011`) | `+0.0059` |
| **🏆 `S1`: MiniLM Column-Name Only** | **0.6606 (`+0.0223`)** | **0.6976 (`+0.0208`)** | **0.7329 (`+0.0096`)** | 0.6761 (`+0.0167`) | 0.8188 (`-0.0086`) | **`+0.0122`** |
| **🏆 `S5`: MiniLM Col-Only + AdaptGate** | 0.6590 (`+0.0207`) | 0.6972 (`+0.0204`) | 0.7316 (`+0.0083`) | **0.6785 (`+0.0191`)** | 0.8190 (`-0.0084`) | `+0.0120` |
| `S2`: MiniLM Cell-Text Only | 0.6434 (`+0.0051`) | 0.6887 (`+0.0119`) | 0.7157 (`-0.0076`) | 0.6625 (`+0.0031`) | 0.7722 (`-0.0551`) | `-0.0085` |
| `S3`: MiniLM Dual-Channel + AdaptGate | 0.6592 (`+0.0209`) | 0.6913 (`+0.0145`) | 0.7300 (`+0.0068`) | 0.6681 (`+0.0087`) | 0.8112 (`-0.0161`) | `+0.0069` |
| `S4`: BGE-small Dual-Channel + AdaptGate | 0.6542 (`+0.0159`) | 0.6884 (`+0.0116`) | 0.7173 (`-0.0059`) | 0.6662 (`+0.0068`) | 0.8091 (`-0.0183`) | `+0.0020` |

### Key Phase B Findings
- **Schema-Level Column Semantics Dominate (`S1` #1 Overall)**: Injecting column-name semantics alone yields **+0.0223 (`Few-Shot 16`)**, **+0.0208 (`Few-Shot 32`)**, **+0.0096 (`Few-Shot 64`)**, and **+0.0167 (`FS-64 + MCAR 30%`)** ROC-AUC on 8 unseen datasets — while being **10× faster** than cell-level encoding!
- **Why Cell-Level Text Hurts Full-Shot (`S2`: -0.0551)**: Adding dense 384-dim embeddings to every cell blurs TabICLv2's crisp exact-match ordinal identity on high-cardinality categories at `N=800`, whereas column-level schema semantics preserve exact cell identities completely.
- **MiniLM > BGE-small under Low-Data Meta-Training**: General-purpose `all-MiniLM-L6-v2` (22M) outperforms retrieval-tuned `bge-small-en-v1.5` (`+0.0069` vs `+0.0020`) on short tabular strings.

<p align="center">
  <img src="results/figures/fig5_semantic_ablation.png" width="88%" alt="Phase B Held-Out Zero-Shot Semantic & Few-Shot Ablation" />
</p>

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
> Official TabICLv2 weights (`jingang/TabICL`) are fetched automatically via `huggingface-hub` on first run (set `export HF_ENDPOINT=https://hf-mirror.com` if needed).

### 2. Run End-to-End Unit Tests (5/5 Smoke Checks)
```bash
python tests/test_smoke.py
```

### 3. Local Post-Training & Evaluation (8 GB VRAM)
```bash
# Optional: build local clean graph_scm prior cache (5x faster on Windows)
python scripts/gen_prior_cache.py --task clf --n_tables 1024 --seq_len 512 --max_features 32

# Train M3 with Q/K/V LoRA for 500 steps (~8 min on RTX 4060)
python scripts/train_post.py --name m3_local_500 --task clf --steps 500 \
  --prior_cache results/prior_cache/clf_n1024_r512_c32.pt \
  --batch_size 8 --micro_batch_size 2 --lora_qkv

# Evaluate across 5 missingness regimes + zero-shot imputation RMSE
python scripts/eval_miss.py --ckpt results/runs/m3_local_500/step-00500.pt --task clf --suite fast

# Generate summary tables & publication figures
python scripts/compare_results.py --task clf --suite fast
python scripts/plot_results.py --suite full
```

### 4. Full Cloud Ablations (Single RTX 4090 / 3090 24 GB, 5,000 Steps)
```bash
bash scripts/run_cloud_ablations.sh clf   # Classification M1->M4 (~20h on 4090)
bash scripts/run_cloud_ablations.sh reg   # Regression M1->M4
bash scripts/run_cloud_ablations.sh all   # Both CLF + REG + figures
```

### 5. Phase B: Semantic Adapter Training & Evaluation (8 GB VRAM, ~10 min)
```bash
# Requires sentence-transformers for the frozen text encoder
pip install sentence-transformers

# Meta-train S1 (Column-Name Only) stacked on Phase A m3_clf
python scripts/train_semantic.py --name sem_s1 --init_delta results/runs/m3_clf/step-05000.pt --sem_mode col_only

# Evaluate zero-shot transfer on 8 held-out TabArena datasets
python scripts/eval_semantic.py --ckpts official S1=results/runs/sem_s1/step-00400.pt
```

---

## Repository Structure

```text
OmniTabICL/
├── omnitabicl/
│   ├── model_wrapper.py        # MissTabICL (Blocks 1-4, 84-layer QKV/Out/FFN LoRA, impute())
│   ├── missing_prior.py        # Pure-PyTorch Kumo 4-family missingness prior + LimiX-2 query mask
│   ├── semantic.py             # Phase B SemanticAdapter & Context-Size Adaptive Gate
│   ├── inference.py            # NaN-preserving preprocessing & FP32 Latin ensemble inferencer
│   └── eval_data.py            # Self-contained TabArena v0.1 / OpenML dataset loader
├── scripts/
│   ├── train_post.py           # Phase A continual post-training (online graph_scm or --prior_cache)
│   ├── eval_miss.py            # Fast (9 clf / 4 reg) & Full (25 clf / 11 reg) + imputation eval
│   ├── train_semantic.py       # Phase B cross-dataset episodic semantic meta-training
│   ├── eval_semantic.py        # Phase B held-out 8-dataset few-shot & missingness eval
│   ├── eval_xgb_full.py        # XGBoost Native NaN 36-dataset baseline
│   ├── build_benchmark_suite.py# Downloads & caches 36 TabArena v0.1 datasets
│   ├── gen_prior_cache.py      # Multi-threaded local graph_scm cache generator
│   ├── compare_results.py      # Markdown tables with paired Wilcoxon p-values
│   ├── plot_results.py         # Publication-ready figures
│   ├── run_local_rehearsal.py  # Local 8 GB CRN rehearsal runner
│   └── run_cloud_ablations.sh  # Resumable cloud 5,000-step M1->M4 runner + step sweep
├── tests/
│   └── test_smoke.py           # 5-part end-to-end verification suite
└── results/                    # Baselines, cloud JSONs, summary tables & figures
```

---

## Roadmap

- [x] **Phase A (Engineering & Local Verification)**: Zero-init `MissTabICL` (Blocks 1–4 + 84-layer QKV LoRA), 36-dataset TabArena suite, 5/5 unit tests, local CRN A/B validation.
- [x] **Phase A (Cloud 5,000-Step CLF Ablations)**: Full `M1 → M4` 5,000-step RTX 4090 runs, checkpoint sweeps (`1k–5k`), 25-dataset Wilcoxon significance analysis, `-13.4%` zero-shot imputation RMSE, and mechanistic interpretability plots.
- [x] **Phase B (Semantic Adapter)**: Dual-channel zero-init `SemanticAdapter` + Context-Size Adaptive Gate (`omnitabicl/semantic.py`), MiniLM vs BGE-small encoder A/B test, column vs cell channel ablation, achieving **+0.0223 ROC-AUC** (`Few-Shot 16`) & **+0.0208** (`Few-Shot 32`) on 8 unseen TabArena datasets.

---

## Acknowledgments & License

Built on top of [TabICLv2](https://github.com/soda-inria/tabicl), synthesizing architectural ideas from NVIDIA Kumo Tabular, LimiX-2, and Google TabFM, evaluated on [TabArena](https://tabarena.ai/). Released under the [MIT License](LICENSE).
