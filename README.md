# DeltaTabICL

**Weight-Compatible Continual Post-Training of Tabular In-Context Learners for Missingness, Shift, and Zero-Shot Imputation**

[English](README.md) | [中文说明](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Delta%20Weights-yellow.svg)](https://huggingface.co/Yuri-Mizuki/DeltaTabICL)

> **DeltaTabICL** upgrades frozen **TabICLv2 (28M)** via **strictly zero-initialized continual post-training (2.73–2.80 MB core delta checkpoints)**, guaranteeing exact Step-0 equivalence (`max_abs_diff < 2.3e-5`) and preserving clean-table accuracy within tight bootstrap bounds (`95% CI [-0.0001, +0.0017]` nRMSE).
>
> Across **36 TabArena datasets** (25 classification, 11 regression) and an **18-table disjoint OpenML diagnostic suite**, controlled ablations establish three main findings:
> 1. **Zero-Init PEFT Matches Full Fine-Tuning at 1/40th the Parameters**: 2.73 MB rank-8 LoRA + `NaN`-entry (**M1**) achieves Holm-corrected symmetric regression gains across all 4 missingness mechanisms (`p_Holm ≤ 0.0068`), generalizes zero-shot to multivariate logistic MAR (`p ≤ 0.0068`), and matches 29.2M-parameter **Full-FT** (117 MB; `p ≥ 0.10` across all 4 regimes) while avoiding Full-FT's lack of shift recovery.
> 2. **Asymmetric Query-Side Masking Drives Shift Robustness Across MCAR & Non-MCAR Shifts; CCMM Unlocks Zero-Shot Imputation**: Under *test-time missingness shift* (clean train → corrupted test), adding a zero-parameter 15% random mask strictly to query rows during training (**M1+QueryMask15**, 2.73 MB) accounts for essentially all shift recovery across both MCAR (`asym_test_mcar_50`: **`-14.3%` reg. nRMSE**, `p=0.0020`; **`-19.6%` clf. Log-Loss**, `p<1e-4`) and three non-MCAR shifts (Block, MNAR censoring, and target-correlated MNAR; `p_Holm ≤ 0.0049` reg., `p_Holm ≤ 0.0016` clf. Log-Loss) — outperforming missingness-augmented tuned GBDTs, TabPFNv2, clean-fit impute-then-predict pipelines, and even an oracle zero-training context-drop control (`B0 ctx-drop 50%`) on reg. nRMSE (`p=0.032`) and clf. AUC (`p=0.034`). Attaching **CCMM** (**M1+CCMM**, 2.80 MB) independently enables single-pass zero-shot `impute()` (`-8.2%` to `-13.4%` RMSE vs Mean in 21.6–40.8 ms, 9–18× faster than MissForest).
> 3. **Actionable Engineering Pitfalls & Cautionary Negative Findings**: `bfloat16` autocast under repeated mean imputation triggers severe attention collapse even on frozen official TabICLv2 (`0.7940 → 0.4417` AUC on `GiveMeSomeCredit`), categorical `-1` codes must be protected from numeric `nanmean` collisions, two-stage *impute-then-predict* and 2-pass self-imputation hurt MNAR accuracy, and explicit hierarchical attention biases (**HierAttn**) add `+20.3%` SDPA latency without significant shift lift. Finally, on 18 disjoint OpenML tables, shuffled- and zero-input controls show that apparent few-shot gains from a 0.76 MB MiniLM column-name adapter (`+0.0117` at `FS-16`) persist identically under shuffled or all-zero embeddings (`+0.0119`–`+0.0149`), reflecting an input-agnostic real-table bias residual rather than lexical column semantics.

---

## Deployment Guide: Which Variant Should You Use?

| Variant | Delta Size | Latency vs B0 (`1000×20`) | Best Use Case |
|---|---:|---:|---|
| **`M1`** (LoRA + `NaN`-entry) | **2.73 MB** | `+8.0%` (`≈0%` merged) | Pure symmetric missingness accuracy & minimum latency |
| **`M1+QueryMask15`** (+15% query mask, no CCMM) | **2.73 MB** | `+8.0%` (`≈0%` merged) | **Simplest, zero-extra-parameter recipe for test-time missingness shift** |
| **`M1+CCMM`** (+CCMM head, no HierAttn) | **2.80 MB** | `+7.5%` (same-session) | **Unified low-latency default for shift robustness + zero-shot `impute()`** |
| **`M3` / `M4`** (+HierAttn / +Fourier) | 2.81–2.86 MB | `+30.4%` / `+32.5%` | Best continuous `impute()` (`M4`: `-13.4%` RMSE); ablated extensions |
| `S1_ext_B0` / `S1_ext` (Diagnostic, negative result) | 0.76 / 3.57 MB | `+54.1%` (`S1_ext`) | Diagnostic study only — see Section 5.1 (not recommended for deployment) |

---

## Key Quantitative Results (36 TabArena Datasets, 5-Fold CV)

### 1. Test-Time Missingness Shift (`asym_test_mcar_50`: Clean Train → 50% MCAR Test)

| Model | Delta (MB) | Reg. nRMSE (↓, 11) | Clf. AUC (↑, 25) | Clf. Log-Loss (↓, 25) | Clf. Brier (↓, 25) | `TF_row` Cos Dist (Reg / Clf ↓) |
|---|---:|---:|---:|---:|---:|---|
| Official TabICLv2 (`B0`) | 0.00 | 0.8707 | 0.7264 | 0.5533 | 0.3385 | 0.2115 / 0.2616 |
| XGBoost-Tuned + MeanImp | — | 0.8535 | 0.7233 | 0.5334 | 0.3149 | — |
| XGBoost-Tuned + MissAug | — | 0.7772 | 0.7444 | 0.4591 | 0.2845 | — |
| LightGBM-Tuned + MissAug | — | 0.7776 | 0.7444 | 0.4619 | 0.2855 | — |
| TabPFNv2 (Native NaN) | — | 0.8592 | 0.7240 | 0.5312 | 0.3260 | — |
| *TabPFN-v3 (233 MB, Reg. Ref.)* | *233* | *0.7580* | — | — | — | — |
| Full-FT (29.2M, no LoRA) | 117.0 | 0.8759 (`p=.831`) | — | — | — | 0.2126 / — |
| `M1` (LoRA + `NaN`-entry) | 2.73 | 0.8585 | 0.7328 | 0.5408 | 0.3336 | 0.2067 / 0.2526 |
| `M2` (+HierAttn) | 2.74 | 0.8499 | 0.7486 | 0.5033 | 0.3126 | 0.1841 / 0.2366 |
| **`M1+QueryMask15` (no CCMM)** | **2.73** | **0.7459 (`-14.3%`)** | **0.7660** | **0.4447 (`-19.6%`)** | **0.2805** | **0.1561 / 0.2029** |
| **`M1+CCMM` (no HierAttn)** | **2.80** | **0.7450 (`-14.4%`)** | 0.7652 | 0.4471 (`-19.2%`) | 0.2820 | 0.1557 / 0.2172 |
| **`M3` (+HierAttn+CCMM, 3-seed)** | 2.81 | `0.7471 ± .0017` | **`0.7690 ± .0009`** | **`0.4373 ± .0008`** | **`0.2754 ± .0005`** | **0.1271 / 0.1768** |

> **Causal Takeaway**: `M1+QueryMask15` (zero extra parameters beyond `M1`) is statistically equivalent to `M1+CCMM` within tight 95% paired bootstrap CIs (`[-0.0012, +0.0031]` reg nRMSE; `[-0.0057, +0.0005]` clf Log-Loss), proving that asymmetric query-side masking—not CCMM reconstruction loss—drives shift robustness.

### 2. Symmetric Missingness & Out-of-Distribution Logistic MAR (11 Regression Datasets, nRMSE ↓)

| Model | Clean | MCAR 30% | Block 30% | MNAR Censor | MNAR Inform. | Avg 4-Regime Δ | OOD MAR 30% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official TabICLv2 (`B0`) | **0.4519** | 0.6619 | 0.6464 | 0.6017 | 0.5473 | — | 0.6387 |
| B0 + MissInd (Zero-Train Concat) | **0.4519** | 0.6618 | 0.6463 | 0.5986 | 0.5421 | `-0.0021` | — |
| TabPFNv2 (Native NaN) | 0.4625 | 0.6602 | 0.6457 | 0.6118 | 0.5494 | `+0.0025` | — |
| XGBoost / LightGBM (Tuned) | 0.499 / 0.500 | 0.683 / 0.686 | 0.675 / 0.676 | 0.621 / 0.620 | 0.577 / 0.579 | `+0.025 ~ +0.026` | 0.668 / 0.671 |
| Full-FT (29.2M, 117 MB) | 0.4523 | 0.6500 (`p=.001`) | 0.6416 (`p=.010`) | 0.5973 (`p=.005`) | **0.5364** (`p=.005`) | `-0.0080` | — |
| **`M1` (LoRA+NaN, 2.73 MB)** | 0.4528 | 0.6498 (`p=.002`) | **0.6407 (`p=.002`)** | **0.5949 (`p<.001`)** | 0.5373 (`p=.007`) | **`-0.0087`** | 0.6315 (`p=.002`) |
| `M1+QueryMask15` (2.73 MB) | 0.4535 | 0.6490 (`p=.003`) | 0.6431 (`p=.054`) | 0.6005 (`p=.638`) | 0.5406 (`p=.148`) | `-0.0060` | — |
| `M1+CCMM` (2.80 MB) | 0.4538 | 0.6489 (`p=.005`) | 0.6436 (`p=.054`) | 0.6008 (`p=.577`) | 0.5406 (`p=.175`) | `-0.0059` | **0.6314 (`p=.007`)** |
| `M4` (+Fourier, 2.86 MB) | 0.4537 | **0.6483 (`p=.007`)** | 0.6413 (`p=.024`) | 0.5992 (`p=.413`) | 0.5427 (`p=.638`) | `-0.0065` | 0.6324 (`p=.005`) |

- **Two-Stage Impute-then-Predict Fails on MNAR**: Preprocessing with KNNImputer (`+0.0397`), MICE (`+0.0118`), or MissForest (`+0.0174`, `+1.65s/fold`) before frozen `B0` degrades average regression nRMSE across the 4 regimes, whereas 1-pass `DeltaTabICL M1` improves all 4 regimes significantly (`p_Holm ≤ 0.0068`).
- **Large-Table Extrapolation (6,000 rows, zero retraining)**: `M1` maintains `-0.0098` MCAR and `-0.0058` MNAR Informative regression gains over `B0` (`-0.0558` vs LightGBM).

### 3. Zero-Shot Imputation & Cautionary Negative Result on Column-Name Semantics

- **Zero-Shot `impute()` (30% MCAR)**: `M1+CCMM` / `M3` / `M4` cut standardized RMSE by **-8.2% to -13.4%** vs Mean in **21.6–40.8 ms/table** (9–18× faster than MissForest, avoiding MICE divergence on collinear tables).
- **Cautionary Negative Result (`SemanticAdapter`, 18 Held-Out OpenML Tables)**: A 0.76 MB MiniLM column-name adapter with smooth decay $w(N)=(1+(N/128)^2)^{-1}$ (`S1_ext_B0`) appears to lift `FS-16` AUC (`+0.0117`, `p_raw=0.043`, `p_Holm=0.173`), but shuffled-embedding (`+0.0119`), all-zero input (`+0.0126`), and retrained-shuffled (`+0.0149`, `p_Holm=0.031`) negative controls match or exceed real column names and reproduce the entire `tic-tac-toe` collapse at `FS-64` (`-0.273` real vs `-0.276` zero-input). Always pair real-table semantic adapters with shuffled/zero-input controls.

<p align="center">
  <img src="paper/figures/fig_architecture.png" width="94%" alt="DeltaTabICL Dual-Stage Architecture" />
</p>
<p align="center">
  <img src="paper/figures/fig_stress_and_shift.png" width="94%" alt="Missingness-Rate Sweep and Test-Time Missingness Shift" />
</p>

---

## Quickstart

### 1. Install Dependencies & Verify Unit Tests (10/10 Passing)
```bash
pip install -r requirements.txt
python tests/test_smoke.py
python tests/test_semantic.py
```
> Official TabICLv2 weights (`jingang/TabICL`) download automatically via `huggingface-hub` on first run (set `export HF_ENDPOINT=https://hf-mirror.com` if needed).

### 2. Train Core Phase A Recipes
```bash
# M1 (symmetric missingness default, 2.73 MB)
python scripts/train_post.py --name m1_reg --task reg --steps 5000 \
  --seq_len 1024 --max_features 64 --batch_size 32 --micro_batch_size 4 \
  --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --miss_prob 0.70 --no_hier_attn --no_ccmm

# M1+QueryMask15 (zero-extra-parameter test-time shift default, 2.73 MB)
python scripts/train_post.py --name m1_qmask_reg --task reg --steps 5000 \
  --seq_len 1024 --max_features 64 --batch_size 32 --micro_batch_size 4 \
  --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --miss_prob 0.70 \
  --ccmm_extra_prob 0.15 --force_query_extra_mask --no_hier_attn --no_ccmm

# M1+CCMM (low-latency unified shift + zero-shot impute() default, 2.80 MB)
python scripts/train_post.py --name m1c_reg --task reg --steps 5000 \
  --seq_len 1024 --max_features 64 --batch_size 32 --micro_batch_size 4 \
  --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --miss_prob 0.70 \
  --ccmm_extra_prob 0.15 --ccmm_weight -1 --no_hier_attn
```

### 3. Evaluate & Reproduce Paper Figures
```bash
python scripts/eval_miss.py --ckpt results/runs/m1_reg/step-05000.pt --task reg --suite full --n_estimators 4
python scripts/eval_ccmm_rep_shift.py
python scripts/eval_mar_generalization.py
python scripts/make_paper_figures.py
python scripts/make_stress_figure.py
```

---

## Repository Structure

```text
DeltaTabICL/
├── deltatabicl/                 # Core Python package
│   ├── model_wrapper.py         # MissTabICL (LoRA, NaN-entry, CCMM, optional HierAttn/Fourier, impute())
│   ├── missing_prior.py         # 4-family Kumo-style missingness prior + asymmetric query-side masking
│   ├── semantic.py              # Phase B SemanticAdapter & smooth context-size decay w(N)
│   ├── inference.py             # NaN-preserving preprocessing & strict FP32 Latin ensemble inferencer
│   └── eval_data.py             # TabArena v0.1 / OpenML benchmark loader
├── scripts/                     # Training, evaluation, causal controls, and figure generation scripts
│   ├── train_post.py            # Core continual post-training (M0-M4, M1+QueryMask15, M1+CCMM, Full-FT)
│   ├── eval_miss.py             # Main symmetric missingness & shift evaluator
│   ├── eval_asym_nonmcar.py     # Non-MCAR test-time shift benchmark (Block, MNAR Censor, MNAR Inf.)
│   ├── eval_semantic_controls.py# Shuffled- and zero-input negative controls for SemanticAdapter
│   └── launchers/               # Shell scripts for multi-arm / multi-seed ablation runs
├── tests/                       # 10 unit tests covering Step-0 equivalence, gradients, delta reload, impute()
├── paper/                       # TMLR / arXiv LaTeX sources (`main.tex`, `tmlr_blind.tex`) & vector figures
└── results/                     # JSON benchmark outputs, summary markdown tables, and figures
```

---

## Acknowledgments & License

Built on top of [TabICLv2](https://github.com/soda-inria/tabicl) and evaluated on [TabArena](https://tabarena.ai/) and [OpenML-CC18](https://www.openml.org/). Released under the [MIT License](LICENSE).
