# OmniTabICL

**面向 TabICLv2 的权重兼容型持续后训练与架构扩展框架**

[English](README.md) | [中文说明](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

> **OmniTabICL** 在官方预训练权重 **TabICLv2 (28M)** 之上，通过**严格零初始化的新增架构分支**与**轻量持续后训练（仅 ~1.7% 可训练参数，增量权重仅 ~1.94 MB）**，将其升级为具备原生缺失值感知与零样本特征填补能力的表格基础模型：在干净表格上保持**第 0 步数学等价（`max_abs_diff < 2.3e-5`）**与零遗忘，并在单张消费级 8 GB 显卡（RTX 4060）上完成全链路验证。

---

## 研究动机：官方 TabICLv2 的两处源码硬伤

通过拆解官方 TabICLv2 源码，我们定位到它在缺失值场景下退化的两个直接原因：

1. **预训练全程零缺失暴露**：在合成数据生成器（`prior/_graph_scm.py`）中，只要生成的表格出现任何 `NaN`，整张表就会被清零（`y = -100`）。3500 万张预训练表中，主干网络从未见过真实缺失值。
2. **推理阶段盲目均值填充**：在 `_sklearn/preprocessing.py` 中，数值列缺失直接被 `SimpleImputer(strategy="mean")` 替换且不保留缺失掩码，直接抹除了非随机缺失（MNAR，如尾值截尾、标签相关缺失）中蕴含的关键判别信号。

---

## 架构设计：阶段 A（`MissTabICL`）

阶段 A 综合了三家开源顶会模型的核心思路（**NVIDIA Kumo**、**清华 LimiX-2**、**Google TabFM**），并提出原创的**三层层次化缺失感知注意力（3-Level Hierarchical Missingness-Aware Attention）**。所有新模块均严格零初始化，确保第 0 步与官方 TabICLv2 完全等价：

```mermaid
flowchart TB
    X["原始表格 X + 真实缺失掩码 M"] --> B1["积木 1：零初始化 NaN-Aware 入口<br/>(Kumo 4 类真实缺失先验 + 63 层 LoRA)"]
    X --> B4["积木 4（可选）：零初始化残差<br/>Fourier 频谱编码 (TabFM)"]
    B1 --> COL["TF_col（3 层列内注意力）<br/>+ Level-1 逐头缺失 Key 偏置"]
    B4 --> COL
    COL --> ROW["TF_row（3 层行内注意力）<br/>+ Level-2 逐头缺失特征偏置<br/>+ 行完整度条件化"]
    ROW --> B3["积木 3：CCMM 完形填空重建头<br/>(LimiX-2 稠密特征监督 + 零样本 impute())"]
    ROW --> ICL["TF_icl（12 层上下文注意力）<br/>+ Level-3 样本行完整度注意力偏置"]
    ICL --> PRED["分类 / 分位数回归头<br/>(+ 可选两阶段自填补推理)"]
```

| 模块 | 来源 / 贡献 | 核心机制 |
|---|---|---|
| **积木 1** | NVIDIA Kumo Tabular | 纯 PyTorch 移植 4 类真实缺失先验（`MaskRandom` / `MaskStructured`[Rows, Block, ByTarget, Censoring] / `MaskLatent` / `MaskNearEmpty`）+ 零初始化 `NaN-aware` 嵌入 + 63 层 LoRA（仅 ~1.7% 可训练参数）。 |
| **积木 2** | **原创核心** | **三层层次化缺失感知注意力**（`TF_col → TF_row → TF_icl`），在列、行、样本三级注意力上注入逐头零初始化缺失偏置与行完整度统计特征。 |
| **积木 3** | 清华 LimiX-2 | 挂载在 `tf_row.blocks[:-1]` 格子特征上的 **CCMM 完形填空重建头**，提供稠密特征监督，并解锁**零样本缺失值填补（`impute()`）**。 |
| **积木 4** | Google TabFM | 零初始化**残差 Fourier 频谱编码**（`--use_fourier`），增强连续数值与回归任务表征。 |

### 关键工程发现与数值保护
- **严格 FP32 推理与训练**：在 `bf16` 混合精度下遇到重复均值填充值时，连官方 TabICLv2 都会在部分高缺失数据上发生注意力塌陷（`task363673 block_30: 0.7940 → 0.4417`）。切换严格 FP32 后彻底消除塌陷，且本地显存仅占 **~650 MB**。
- **高基数类别列 `-1` 保护**：预处理后仅对数值列恢复 `NaN`，类别列完整保留官方 `-1` 序号编码，同时把完整的布尔 `missing_mask` 传入模型。
- **差分学习率与多任务平衡**：LoRA 使用 `1e-4`，零初始化新分支使用 `10×`（`1e-3`）；自动平衡 `ccmm_weight`（分类 `0.10` / 回归 `0.02`）。

---

## 实验结果

### 1. 本地 500 步控制变量预演（RTX 4060 8GB，约 7 分钟/组，9 个分类数据集，5 折 CV）

在快速基准子集（`--suite fast`，ROC-AUC ↑）上的对比结果：

| 模型 | Clean | MCAR 30% | Block 30% | MNAR 截尾 30% | MNAR 标签相关 30% | 缺失平均 Δ |
|---|---:|---:|---:|---:|---:|---:|
| **官方 TabICLv2 (B0)** | 0.8268 | 0.7729 | **0.7842** | 0.7651 | 0.9402 | `0.0000` |
| 朴素拼接 0/1 缺失列 (B1) | 0.8268 | 0.7686 | 0.7834 | 0.7729 | 0.9475 | `+0.0025` |
| `M1`（仅积木 1：Kumo + LoRA） | **0.8272** | 0.7762 | 0.7826 | **0.7751** | 0.9454 | `+0.0042` |
| **`M2`（+ 积木 2：三层缺失注意力）** | 0.8267 | **0.7792** | 0.7819 | 0.7745 | **0.9459** | **`+0.0048`** |
| `M3`（+ 积木 3：CCMM，旧 `w=0.5`） | 0.8265 | 0.7741 | 0.7818 | 0.7706 | 0.9420 | `+0.0015` |

- **干净表零遗忘**：`M2` 仅训练 500 步即在干净表上几乎零掉点（`0.8267 vs 0.8268`），同时在随机缺失（`+0.0064`）、截尾缺失（`+0.0094`）和标签相关缺失（`+0.0057`）上全面超过原版。
- **零样本缺失值填补（`impute()`）**：官方 TabICLv2 无法执行特征填补；`M3` 仅 500 步即达到 **0.7936–0.8103 RMSE**，显著优于均值填充 **0.8582**（整体降低 **6%～8.5%**，在 `openml-abalone` 上降低 **22%**）。

<p align="center">
  <img src="results/figures/fig1_missingness_clf_fast.png" width="49%" alt="分类缺失值基准对比" />
  <img src="results/figures/fig2_imputation_rmse.png" width="49%" alt="零样本缺失值填补 RMSE 对比" />
</p>

### 2. 可解释性分析：三层缺失注意力自己学到了什么？

可视化训练后零初始化的 `HierMissingBias` 权重可以看到模型在三级 Transformer 上自发涌现出清晰的物理直觉：
- **`TF_col`（全部 3 层）**与 **`TF_row`（全部 3 层）**：自发学出对缺失 Key 的负注意力偏置，且不同注意力头出现明显分工；
- **`TF_icl`（第 8–11 层）**：最后 4 个决策层学会主动降权高缺失样本行。

<p align="center">
  <img src="results/figures/fig3_hier_attn_mvp_m3_500.png" width="85%" alt="三层缺失感知注意力偏置可视化" />
</p>

### 3. 全量 36 数据集 TabArena v0.1 基线（`--suite full`，5 折 CV）

25 个分类数据集（含 7 个真实自然缺失数据集）与 11 个回归数据集的官方 TabICLv2 与 XGBoost 基线已全部评测完毕，可直接用于云端 5000 步正式消融（`scripts/run_cloud_ablations.sh`）：

| 任务（数据集数） | 模型 | Clean | MCAR 30% | Block 30% | MNAR 截尾 30% | MNAR 标签相关 30% | 真实自然缺失（7 集） |
|---|---|---:|---:|---:|---:|---:|---:|
| **分类 (25)** ROC-AUC ↑ | 官方 TabICLv2 (B0) | 0.8378 | 0.7903 | 0.8010 | 0.7779 | 0.9726 | 0.8399 |
| **分类 (25)** ROC-AUC ↑ | XGBoost 原生 NaN (B1) | 0.8112 | 0.7672 | 0.7740 | 0.7592 | 0.9672 | 0.7983 |
| **回归 (11)** nRMSE ↓ | 官方 TabICLv2 (B0) | 0.4519 | 0.6619 | 0.6464 | 0.6017 | 0.5473 | — |
| **回归 (11)** nRMSE ↓ | XGBoost 原生 NaN (B1) | 0.5059 | 0.6965 | 0.6828 | 0.6290 | 0.5865 | — |

---

## 快速上手

### 1. 安装依赖
```bash
pip install -r requirements.txt
```
> 首次运行将自动通过 `huggingface-hub` 拉取官方 TabICLv2 权重（`jingang/TabICL`）。

### 2. 运行 5 项全链路单元测试
验证缺失先验合法性、分类/回归第 0 步精确等价（`<2.3e-5`）、全模块梯度流、紧凑增量权重存盘复现（`0.00e+00` 误差）与零样本 `impute()`：
```bash
python tests/test_smoke.py
```

### 3. 本地单卡（8 GB 显存）训练与评测
```bash
# 可选：多线程生成干净 graph_scm 本地缓存（Windows 下提速 5x+）
python scripts/gen_prior_cache.py --task clf --n_tables 1024 --seq_len 512 --max_features 32

# 训练 M2（积木 1 + 原创三层缺失注意力），500 步（RTX 4060 约 7 分钟）
python scripts/train_post.py --name m2_clf_500 --task clf --steps 500 \
  --prior_cache results/prior_cache/clf_n1024_r512_c32.pt \
  --batch_size 8 --micro_batch_size 2 --no_ccmm

# 评测 5 种缺失场景 + 零样本填补 RMSE
python scripts/eval_miss.py --ckpt results/runs/m2_clf_500/step-00500.pt --task clf --suite fast

# 自动生成对比表与论文级图表
python scripts/compare_results.py --suite fast
python scripts/plot_results.py
```

### 4. 云端单卡 RTX 4090（24 GB）正式 5000 步全量消融
```bash
# 下载并缓存 36 个 TabArena 数据集
python scripts/build_benchmark_suite.py

# 一键启动可断点续跑的 M1 -> M4 全量消融（分类 + 回归）
bash scripts/run_cloud_ablations.sh
```

---

## 目录结构

| 路径 | 说明 |
|---|---|
| `omnitabicl/` | 核心库模块（`model_wrapper.py`、`missing_prior.py`、`inference.py`、`eval_data.py`）。 |
| `scripts/` | 训练、缓存构建、基准评测、对比制表、绘图与云端消融脚本。 |
| `tests/` | 5 项全链路单元测试（`test_smoke.py`）。 |
| `results/` | 评测结果 JSON、论文级图表与 benchmark 清单（大缓存与权重已 `.gitignore`）。 |

---

## 路线图

- [x] **阶段 A（工程与本地验证）**：零初始化 `MissTabICL`（积木 1–4）、36 数据集 TabArena 评测基准、TabICLv2 / XGBoost 全量基线、5/5 单元测试、4 组本地控制变量预演与可解释性图表。
- [ ] **阶段 A（云端正式消融）**：RTX 4090 上运行 5000 步在线 `graph_scm` 消融（`M1 → M4`，`seq_len=1024, max_features=64`）与 36 数据集显著性检验报告。
- [ ] **阶段 B（语义理解适配器）**：复用同一 `ColEmbedding` 入口注入冻结语言模型语义适配器（借鉴 SAP-RPT-1 / ConTextTab / TabSTAR），支持列名与文本单元格语义理解。

---

## 致谢与许可

基于 [TabICLv2](https://github.com/soda-inria/tabicl) 构建，架构思路参考 NVIDIA Kumo Tabular、LimiX-2 与 Google TabFM，评测基准基于 [TabArena](https://tabarena.ai/)。

本项目采用 [MIT License](LICENSE) 开源。
