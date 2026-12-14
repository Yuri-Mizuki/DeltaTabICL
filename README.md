# OmniTabICL

**Weight-Compatible Continual Post-Training & Architectural Extensions for TabICLv2**

[English](README.md) | [中文说明](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

> **OmniTabICL** upgrades official pretrained **TabICLv2 (28M)** into a missingness-aware, self-imputing tabular foundation model via **zero-initialized architectural branches** and **low-rank continual post-training (~1.7% trainable parameters, ~1.94 MB delta checkpoints)** — achieving **exact Step-0 equivalence** (`max_abs_diff < 2.3e-5`) to official TabICLv2 on clean tables while unlocking strong missing-value robustness and zero-shot feature imputation on a single consumer GPU (8 GB VRAM).

---

## Motivation: Two Smoking Guns in Official TabICLv2

Inspecting the official TabICLv2 codebase reveals why it degrades under structured or informative missingness:

1. **Zero exposure to missingness during pretraining**: In TabICLv2's synthetic SCM generator (`prior/_graph_scm.py`), any generated table containing `NaN` is wiped to all zeros (`y = -100`). Across 35M pretraining tables, the backbone never observes a real missing value.
2. **Blind mean imputation at inference**: In `_sklearn/preprocessing.py`, numeric `NaN`s are silently replaced by `SimpleImputer(strategy="mean")` with no missingness indicator, destroying MNAR (Missing Not At Random) signals such as tail censoring or label-correlated missingness.

---

## Architecture: Phase A (`MissTabICL`)

`OmniTabICL` Phase A synthesizes ideas from top open-source tabular foundation models (**NVIDIA Kumo**, **LimiX-2**, **Google TabFM**) around an original **3-Level Hierarchical Missingness-Aware Attention** mechanism — all injected strictly with zero initialization so Step-0 outputs match official TabICLv2:

```mermaid
flowchart TB
    X["Raw Table X + Missingness Mask M"] --> B1["Block 1: Zero-Init NaN-Aware Cell Embed<br/>(Kumo 4-Family Prior + 63-Layer LoRA)"]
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
| **Block 1** | NVIDIA Kumo Tabular | Pure-PyTorch port of 4 realistic missingness families (`MaskRandom`, `MaskStructured` [Rows/Block/ByTarget/Censoring], `MaskLatent`, `MaskNearEmpty`) + zero-init `NaN-aware` cell embedding + 63-layer LoRA (~1.7% trainable params). |
| **Block 2** | **Original Core** | **3-Level Hierarchical Missingness-Aware Attention** (`TF_col → TF_row → TF_icl`) with per-head zero-init attention bias and row completeness statistics. |
| **Block 3** | LimiX-2 | **CCMM** masked feature reconstruction head attached to `tf_row.blocks[:-1]` cell tokens, providing dense feature supervision and unlocking **zero-shot missing value imputation** (`impute()`). |
| **Block 4** | Google TabFM | Zero-init **Residual Fourier / Spectral Cell Embedding** (`--use_fourier`) for continuous numerical & regression sensitivity. |

### Key Engineering Findings & Safeguards
- **Strict FP32 Inference & Post-Training**: Under `bf16` autocast with repeated mean-imputed values, even official TabICLv2 suffers severe attention collapse on certain high-missingness datasets (`task363673 block_30: 0.7940 → 0.4417`). Running strict FP32 eliminates this collapse while using only **~650 MB VRAM** locally.
- **Categorical `-1` Preservation**: Numeric columns restore `NaN` after preprocessing while high-cardinality categorical columns preserve their `-1` ordinal code and still pass the full boolean `missing_mask` to the model.
- **Differential Learning Rate & Auto-Balanced Multi-Task Loss**: `1e-4` for LoRA adapters, `10×` (`1e-3`) for zero-init heads, with auto-balanced `ccmm_weight` (`0.10` for classification, `0.02` for regression).

---

## Experimental Results

### 1. Local 500-Step CRN Rehearsal (RTX 4060 8GB, ~7 min / arm, 9 CLF datasets, 5-fold CV)

Evaluating on our fast TabArena subset (`--suite fast`, ROC-AUC ↑):

| Model | Clean | MCAR 30% | Block 30% | MNAR Censor 30% | MNAR Informative 30% | Avg Missing Δ |
|---|---:|---:|---:|---:|---:|---:|
| **Official TabICLv2 (B0)** | 0.8268 | 0.7729 | **0.7842** | 0.7651 | 0.9402 | `0.0000` |
| Naive 0/1 Missing Cols (B1) | 0.8268 | 0.7686 | 0.7834 | 0.7729 | 0.9475 | `+0.0025` |
| `M1` (Block 1: Kumo + LoRA) | **0.8272** | 0.7762 | 0.7826 | **0.7751** | 0.9454 | `+0.0042` |
| **`M2` (+ Block 2: 3-Level HierAttn)** | 0.8267 | **0.7792** | 0.7819 | 0.7745 | **0.9459** | **`+0.0048`** |
| `M3` (+ Block 3: CCMM, old `w=0.5`) | 0.8265 | 0.7741 | 0.7818 | 0.7706 | 0.9420 | `+0.0015` |

- **Zero Clean-Table Forgetting**: `M2` retains `0.8267 vs 0.8268` (`-0.0001`) on clean tables while improving MCAR (`+0.0064`), MNAR-Censor (`+0.0094`), and MNAR-Informative (`+0.0057`) in just 500 steps.
- **Zero-Shot Feature Imputation (`impute()`)**: Official TabICLv2 cannot impute missing values. After 500 steps, `M3` achieves **0.7936–0.8103 RMSE** vs **0.8582** Mean Imputation (**6%–8.5% overall reduction**, up to **-22%** on `openml-abalone`).

<p align="center">
  <img src="results/figures/fig1_missingness_clf_fast.png" width="49%" alt="Classification Missingness Benchmark" />
  <img src="results/figures/fig2_imputation_rmse.png" width="49%" alt="Zero-Shot Imputation RMSE" />
</p>

### 2. Mechanistic Interpretability: What Did 3-Level HierAttn Learn?

Inspecting the learned zero-initialized bias parameters (`HierMissingBias`) reveals spontaneous, interpretable head specialization across all three Transformer hierarchies:
- **`TF_col` (all 3 blocks)** & **`TF_row` (all 3 blocks)**: Learn negative attention bias toward missing keys with distinct per-head specialization.
- **`TF_icl` (blocks 8–11)**: The final 4 in-context decision blocks learn to downweight heavily corrupted context rows.

<p align="center">
  <img src="results/figures/fig3_hier_attn_mvp_m3_500.png" width="85%" alt="Learned 3-Level Hierarchical Missingness Attention Bias" />
</p>

### 3. Full 36-Dataset TabArena v0.1 Baselines (`--suite full`, 5-fold CV)

All 25 classification (including 7 real-world natural-NaN datasets) and 11 regression baselines are pre-evaluated and ready for full 5000-step cloud ablations (`scripts/run_cloud_ablations.sh`):

| Task (Datasets) | Model | Clean | MCAR 30% | Block 30% | MNAR Censor 30% | MNAR Informative 30% | Natural-NaN (7 ds) |
|---|---|---:|---:|---:|---:|---:|---:|
| **CLF (25)** ROC-AUC ↑ | Official TabICLv2 (B0) | 0.8378 | 0.7903 | 0.8010 | 0.7779 | 0.9726 | 0.8399 |
| **CLF (25)** ROC-AUC ↑ | XGBoost Native NaN (B1) | 0.8112 | 0.7672 | 0.7740 | 0.7592 | 0.9672 | 0.7983 |
| **REG (11)** nRMSE ↓ | Official TabICLv2 (B0) | 0.4519 | 0.6619 | 0.6464 | 0.6017 | 0.5473 | — |
| **REG (11)** nRMSE ↓ | XGBoost Native NaN (B1) | 0.5059 | 0.6965 | 0.6828 | 0.6290 | 0.5865 | — |

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
> Official TabICLv2 weights (`jingang/TabICL`) are automatically fetched via `huggingface-hub` on first run.

### 2. Run Unit Tests (5/5 Smoke Checks)
Verifies missingness prior validity, exact Step-0 equivalence (`<2.3e-5`) on both classification & regression, gradient flow across all new modules + 63 LoRA layers, compact delta checkpoint save/load (`0.00e+00` diff), and zero-shot `impute()`:
```bash
python tests/test_smoke.py
```

### 3. Local Post-Training & Evaluation (8 GB VRAM)
```bash
# Optional: generate local clean graph_scm prior cache (5x faster on Windows)
python scripts/gen_prior_cache.py --task clf --n_tables 1024 --seq_len 512 --max_features 32

# Train M2 (Block 1 + 3-Level HierAttn) for 500 steps (~7 min on RTX 4060)
python scripts/train_post.py --name m2_clf_500 --task clf --steps 500 \
  --prior_cache results/prior_cache/clf_n1024_r512_c32.pt \
  --batch_size 8 --micro_batch_size 2 --no_ccmm

# Evaluate across 5 missingness scenarios + zero-shot imputation RMSE
python scripts/eval_miss.py --ckpt results/runs/m2_clf_500/step-00500.pt --task clf --suite fast

# Summarize & plot results
python scripts/compare_results.py --suite fast
python scripts/plot_results.py
```

### 4. Full Cloud Ablations (Single RTX 4090 24 GB, 5000 Steps, 36 Datasets)
```bash
# Build 36-dataset TabArena benchmark cache
python scripts/build_benchmark_suite.py

# Launch resumable M1 -> M4 ablation suite (clf + reg)
bash scripts/run_cloud_ablations.sh
```

---

## Repository Structure

| Path | Description |
|---|---|
| `omnitabicl/model_wrapper.py` | `MissTabICL` wrapper: 4 modular zero-init blocks, 63-layer LoRA, compact ~1.94 MB delta checkpoints, `impute()`, `predict_with_self_impute()`. |
| `omnitabicl/missing_prior.py` | Pure-PyTorch port of Kumo's 4 missingness families + LimiX-2 query masking. |
| `omnitabicl/inference.py` | `MissTabICLInferencer`: NaN-preserving preprocessing (numeric NaN + categorical `-1` + full boolean mask) & FP32 Latin ensemble inference. |
| `omnitabicl/eval_data.py` | Self-contained TabArena v0.1 / OpenML / sklearn-fallback dataset loader and local cache manager. |
| `scripts/train_post.py` | Continual post-training loop (online `graph_scm` or `--prior_cache`, differential LR, auto-balanced CCMM loss). |
| `scripts/gen_prior_cache.py` | Multi-threaded clean `graph_scm` prior cache generator. |
| `scripts/build_benchmark_suite.py` | Downloads & caches 36 TabArena v0.1 datasets (25 clf + 11 reg, including 7 natural-NaN datasets). |
| `scripts/eval_miss.py` / `scripts/eval_xgb_full.py` | Unified fast/full evaluator for TabICLv2, `MissTabICL`, and XGBoost Native NaN. |
| `scripts/probe_missingness.py` | Baseline probe & deterministic 5-regime missingness injectors. |
| `scripts/compare_results.py` / `scripts/plot_results.py` | Automated Markdown tables (with Wilcoxon paired tests) and publication-ready figures. |
| `scripts/run_local_rehearsal.py` / `scripts/run_cloud_ablations.sh` | Reproducible local 4-arm CRN rehearsal and cloud RTX 4090 full ablation scripts. |
| `tests/test_smoke.py` | 5-part end-to-end verification suite. |

---

## Roadmap

- [x] **Phase A (Engineering & Local Verification)**: Zero-init `MissTabICL` (Blocks 1–4), 36-dataset TabArena benchmark suite, full TabICLv2 & XGBoost baselines, 5/5 unit tests, 4-arm local CRN rehearsal, mechanistic interpretability plots.
- [ ] **Phase A (Cloud Scale-Up)**: 5000-step online `graph_scm` ablations (`M1 → M4`, `seq_len=1024, max_features=64`) on RTX 4090 & full 36-dataset significance report.
- [ ] **Phase B (Semantic Adapter)**: Frozen language-model semantic column/cell encoder injected into `ColEmbedding` (inspired by SAP-RPT-1 / ConTextTab / TabSTAR) for rich column-name & free-text tabular reasoning.

---

## Acknowledgments

Built on top of [TabICLv2](https://github.com/soda-inria/tabicl), with architectural inspirations from NVIDIA Kumo Tabular, LimiX-2, and Google TabFM, evaluated on [TabArena](https://tabarena.ai/).

## License

Released under the [MIT License](LICENSE).
