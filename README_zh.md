# OmniTabICL

**面向 TabICLv2 的权重兼容型持续后训练与架构扩展框架**

[English](README.md) | [中文说明](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

> **OmniTabICL** 在官方预训练权重 **TabICLv2 (28M)** 之上，通过**严格零初始化的新增架构分支**与**轻量持续后训练（84 层全链路 LoRA，仅 ~2.5% 可训练参数，增量权重 ~2.8–3.6 MB）**，将其升级为 **“缺失值感知 + 零样本填补 + 语义理解”三合一**表格基础模型：
> - **阶段 A（缺失值与填补）**：25 数据集 TabArena 上取得 **MCAR 30% 统计学显著反超（`+0.0045, p = 0.030`）**、低维表 **4/4 全缺失机制反超（`+0.0104`）**，并将**零样本缺失值填补 RMSE 降低 13.4%**（`abalone` 降低 **35.5%**）。
> - **阶段 B（语义理解适配器）**：在阶段 A (`m3_clf`) 之上叠加仅 **0.69% 参数（19.7 万）**的列名语义适配器（`all-MiniLM-L6-v2`），单张笔记本 RTX 4060 训练 10 分钟即在 **8 个从未见过的 TabArena 真实数据集**上取得 **Few-Shot 16 `+0.0223`** 与 **Few-Shot 32 `+0.0208`** ROC-AUC 巨幅提升！

---

## 研究动机：官方 TabICLv2 的两处源码硬伤

通过拆解官方 TabICLv2 源码，我们定位到它在缺失值场景下退化的两个直接原因：

1. **预训练全程零缺失暴露**：在合成数据生成器（`prior/_graph_scm.py`）中，只要生成的表格出现任何 `NaN`，整张表就会被清零（`y = -100`）。3500 万张预训练表中，主干网络从未见过真实缺失值。
2. **推理阶段盲目均值填充**：在 `_sklearn/preprocessing.py` 中，数值列缺失直接被 `SimpleImputer(strategy="mean")` 替换且不保留缺失掩码，抹除了非随机缺失（MNAR）信号，且原版完全无法执行缺失值特征填补。

---

## 架构设计：阶段 A（`MissTabICL`）

阶段 A 综合了三家开源顶会模型的核心思路（**NVIDIA Kumo**、**清华 LimiX-2**、**Google TabFM**），并提出原创的**三层层次化缺失感知注意力（3-Level Hierarchical Missingness-Aware Attention）**，所有新模块均严格零初始化：

```mermaid
flowchart TB
    X["原始表格 X + 真实缺失掩码 M"] --> B1["积木 1：零初始化 NaN-Aware 入口<br/>(Kumo 4 类真实缺失先验 + 84 层 QKV/Out/FFN LoRA)"]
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
| **积木 1** | NVIDIA Kumo Tabular | 纯 PyTorch 移植 4 类真实缺失先验（`MaskRandom` / `MaskStructured`[Rows, Block, ByTarget, Censoring] / `MaskLatent` / `MaskNearEmpty`）+ 零初始化 `NaN-aware` 嵌入 + 84 层 LoRA（覆盖 Attention `Q/K/V`、`out_proj` 与 FFN；仅 ~2.5% 可训练参数）。 |
| **积木 2** | **原创核心** | **三层层次化缺失感知注意力**（`TF_col → TF_row → TF_icl`），在列、行、样本三级注意力上注入逐头零初始化缺失偏置与行完整度统计特征。 |
| **积木 3** | 清华 LimiX-2 | 挂载在 `tf_row.blocks[:-1]` 格子特征上的 **CCMM 完形填空重建头**，提供稠密特征监督，并解锁**零样本缺失值填补（`impute()`）**。 |
| **积木 4** | Google TabFM | 零初始化**残差 Fourier 频谱编码**（`--use_fourier`），强化连续数值表征与特征重建精度。 |

### 关键工程保障
- **严格 FP32 推理与后训练**：规避了均值重复填充在 `bf16` 下触发的注意力数值崩溃（官方 TabICLv2 在部分数据集上也会出现如 `task363673 block_30: 0.7940 → 0.4417` 的掉点）；在 `seq_len=1024, max_features=64` 下仅占 ~3.5–4.8 GB 显存。
- **类别 `-1` 编码保留**：数值列在预处理后还原 `NaN`，而高基数类别列保留 `-1` 序数编码并同步把完整布尔 `missing_mask` 传入模型。
- **差分学习率与自动多任务配平**：LoRA 适配器使用 `1e-4`，零初始化新头使用 `10×`（`1e-3`），并自动配平 `ccmm_weight`（分类 `0.10` / 回归 `0.02`）。

---

## 实验结果：分类任务（RTX 4090 云端 5,000 步正式消融）

全部 4 组消融（`M1 → M4`）均在在线 `graph_scm` 先验上训练 5,000 步（`seq_len=1024, max_features=64, batch_size=32`，84 层 QKV LoRA，严格 FP32），采用 5 折交叉验证（`n_estimators=4`）评测。

### 1. 全量 25 数据集 TabArena v0.1 基准（`--suite full`，ROC-AUC ↑，配对 Wilcoxon `p` 值）

| 模型 | Clean（0% 缺失） | MCAR 30% | Block 30% | MNAR 截尾 30% | MNAR 标签相关 30% | 缺失平均 Δ | 零样本填补 RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---|
| **官方 TabICLv2 (B0)** | **0.8378** | 0.7903 | **0.8010** | 0.7779 | 0.9726 | — | *不支持*（均值：`0.8582`） |
| XGBoost 原生 NaN (B1) | 0.8112 (`p<.001`) | 0.7672 (`p<.001`) | 0.7740 (`p<.001`) | 0.7592 (`p=.001`) | 0.9672 (`p<.001`) | `-0.0185` | — |
| `M1`（Kumo + 84 层 QKV LoRA） | 0.8371 (`p=.442`) | 0.7909 (`p=.210`) | 0.8007 (`p=.731`) | **0.7784** (`p=1.00`) | **0.9754** (`+0.0029`) | **`+0.0009`** | — |
| `M2`（+ 三层缺失注意力） | 0.8371 (`p=.253`) | 0.7915 (`p=.113`) | 0.7993 (`p=.751`) | 0.7768 (`p=.731`) | 0.9752 (`+0.0027`) | `+0.0003` | — |
| **`M3`（+ LimiX-2 CCMM）** | 0.8364 (`p=.096`) | **0.7948 (`+0.0045, p=.030`)** | 0.8007 (`p=.791`) | 0.7770 (`p=.353`) | 0.9722 | `+0.0007` | `0.7611` (**-11.3%**) |
| **`M4`（+ TabFM Fourier）** | 0.8354 (`p=.148`) | 0.7927 (`p=.071`) | 0.7957 (`p=.339`) | 0.7776 (`p=.381`) | 0.9718 | `-0.0010` | **`0.7430` (-13.4%)** |

### 2. 低维信息密集表子集（`--suite fast`，9 个数据集 ≤10 列，ROC-AUC ↑）

在每列特征都不可替代的低维场景下，缺失感知与 CCMM 重建优势全面放大——`M1` 与 `M3` 均在 **4/4 种缺失机制上全线超越官方 TabICLv2**：

| 模型（第 5,000 步） | Clean | MCAR 30% | Block 30% | MNAR 截尾 30% | MNAR 标签相关 30% | 缺失平均 Δ |
|---|---:|---:|---:|---:|---:|---:|
| **官方 TabICLv2 (B0)** | 0.8268 | 0.7729 | 0.7842 | 0.7651 | 0.9402 | — |
| `M1`（Kumo + QKV LoRA） | 0.8263 | 0.7777 (`+0.0048`) | **0.7864 (`+0.0022`)** | 0.7675 (`+0.0024`) | 0.9483 (`+0.0081`) | **`+0.0044`**（4/4 全胜） |
| `M2`（+ 三层缺失注意力） | **0.8271 (`+0.0003`)** | 0.7786 (`+0.0057`) | 0.7827 | 0.7674 (`+0.0022`) | **0.9486 (`+0.0083`)** | `+0.0037` |
| **`M3`（+ LimiX-2 CCMM）** | 0.8254 | **0.7833 (`+0.0104`)** | 0.7849 (`+0.0007`) | **0.7681 (`+0.0029`)** | 0.9418 (`+0.0015`) | `+0.0039`（4/4 全胜） |
| `M4`（+ TabFM Fourier） | 0.8263 | 0.7809 (`+0.0080`) | 0.7802 | 0.7659 (`+0.0007`) | 0.9426 (`+0.0024`) | `+0.0018` |

### 核心研究发现
1. **干净表零灾难性遗忘**：25 个数据集上 `M1–M4` 均无统计学显著掉点（`p = 0.096–0.442`）。
2. **CCMM 同时驱动随机缺失预测与零样本填补**：加入 CCMM（`M3`）后，全量 25 数据集 `mcar_30` 取得**统计学显著反超（`+0.0045, p = 0.030`）**，低维表飙升 **`+0.0104`**，零样本填补 RMSE 下降 **11.3%**。
3. **Fourier 频谱编码专精连续数值重建**：加入 TabFM Fourier（`M4`）后，零样本连续特征填补 RMSE 进一步压低至 **`0.7430`（整体 -13.4%，`openml-abalone` 暴降 -35.5%，`openml-elevators` -12.9%）**，而对离散分类边界略有过拟合，清晰印证了模块分工。
4. **1,000 → 5,000 步单调健康收敛**：步数扫描曲线证实无过拟合（`M3` MCAR 从 `+0.0063` 稳步升至 `+0.0104`，填补 RMSE 从 `0.7798` 降至 `0.7602`）。

<p align="center">
  <img src="results/figures/fig1_missingness_clf_full.png" width="49%" alt="25数据集全量缺失基准对比" />
  <img src="results/figures/fig2_imputation_rmse.png" width="49%" alt="零样本缺失值填补RMSE对比" />
</p>

### 3. 可解释性分析：5,000 步后三层缺失注意力学到了什么？

可视化 `m3_clf`（5,000 步）学出的 `HierMissingBias` 权重可以看到模型在 `TF_col`、`TF_row`（第 1–2 层强烈负偏置 + 逐头分工）与 `TF_icl`（后半段决策层主动降权残缺样本行）上自发涌现出清晰的物理直觉：

<p align="center">
  <img src="results/figures/fig3_hier_attn_m3_clf.png" width="88%" alt="三层缺失感知注意力偏置可视化（5000步）" />
</p>

---

## 阶段 B：零样本语义理解适配器（`OmniTabICL-Semantic`）

官方 TabICLv2 会丢弃所有列名并把类别文本转成无意义整数。阶段 B 在 `ColEmbedding` 入口注入严格零初始化的 **`SemanticAdapter`（仅 19.7 万参数，占主干 0.69%）**，基于冻结轻量语言模型（`all-MiniLM-L6-v2` / `BAAI/bge-small-en-v1.5`）在 16 个真实 TabArena 数据集上进行**严格零泄露的跨数据集元训练**，直接在 **8 个从未见过的数据集**上评测（叠加在阶段 A `m3_clf` 之上）：

| 模型（叠加在阶段 A `m3_clf` 之上） | Few-Shot 16 | Few-Shot 32 | Few-Shot 64 | FS-64 + MCAR 30% | Full-Shot (800) | 平均 Δ vs 原版 |
|---|---:|---:|---:|---:|---:|---:|
| **官方 TabICLv2 (B0)** | 0.6383 | 0.6768 | 0.7233 | 0.6594 | **0.8274** | — |
| 阶段 A：`m3_clf`（5k 步，无语义） | 0.6413 (`+0.0030`) | 0.6824 (`+0.0056`) | 0.7276 (`+0.0044`) | **0.6770 (`+0.0176`)** | 0.8262 (`-0.0011`) | `+0.0059` |
| **🏆 `S1`：MiniLM 仅列名语义** | **0.6606 (`+0.0223`)** | **0.6976 (`+0.0208`)** | **0.7329 (`+0.0096`)** | 0.6761 (`+0.0167`) | 0.8188 (`-0.0086`) | **`+0.0122`** |
| **🏆 `S5`：MiniLM 仅列名 + 自适应门控** | 0.6590 (`+0.0207`) | 0.6972 (`+0.0204`) | 0.7316 (`+0.0083`) | **0.6785 (`+0.0191`)** | 0.8190 (`-0.0084`) | `+0.0120` |
| `S2`：MiniLM 仅文本单元格 | 0.6434 (`+0.0051`) | 0.6887 (`+0.0119`) | 0.7157 (`-0.0076`) | 0.6625 (`+0.0031`) | 0.7722 (`-0.0551`) | `-0.0085` |
| `S3`：MiniLM 双通道 + 自适应门控 | 0.6592 (`+0.0209`) | 0.6913 (`+0.0145`) | 0.7300 (`+0.0068`) | 0.6681 (`+0.0087`) | 0.8112 (`-0.0161`) | `+0.0069` |
| `S4`：BGE-small 双通道 + 自适应门控 | 0.6542 (`+0.0159`) | 0.6884 (`+0.0116`) | 0.7173 (`-0.0059`) | 0.6662 (`+0.0068`) | 0.8091 (`-0.0183`) | `+0.0020` |

### 阶段 B 核心消融发现
- **列名级 Schema 语义完胜单元格文本注入（`S1` 全场第一）**：仅注入列名语义即在 8 个未见数据集上取得 **Few-Shot 16 `+0.0223`**、**Few-Shot 32 `+0.0208`**、**Few-Shot 64 `+0.0096`** 与 **FS-64+MCAR30 `+0.0167`** ROC-AUC 的全面反超，且推理速度比单元格编码快 **10×**！
- **为什么单元格文本注入会伤及大样本（`S2` Full-Shot -0.0551）**：把 384 维稠密文本向量直接叠加到每个单元格会模糊 TabICLv2 在大样本高基数类别上的精确匹配能力；而列名级语义完全保留了单元格精确数值/类别身份。
- **小数据元训练下 MiniLM 优于 BGE-small**：通用语义编码器 `all-MiniLM-L6-v2`（22M）比检索向 `bge-small-en-v1.5` 泛化更平滑（`+0.0069 vs +0.0020`）。

<p align="center">
  <img src="results/figures/fig5_semantic_ablation.png" width="88%" alt="阶段 B 未见数据集零样本语义与少样本消融图" />
</p>

---

## 快速上手

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行 5 项端到端单元测试
python tests/test_smoke.py

# 3. 本地单卡（8 GB）训练与评测
python scripts/gen_prior_cache.py --task clf --n_tables 1024 --seq_len 512 --max_features 32
python scripts/train_post.py --name m3_local_500 --task clf --steps 500 \
  --prior_cache results/prior_cache/clf_n1024_r512_c32.pt \
  --batch_size 8 --micro_batch_size 2 --lora_qkv
python scripts/eval_miss.py --ckpt results/runs/m3_local_500/step-00500.pt --task clf --suite fast

# 4. 云端单卡（24 GB）5,000 步正式消融
bash scripts/run_cloud_ablations.sh clf

# 5. 阶段 B：语义理解适配器训练与评测（8 GB 显存，约 10 分钟）
pip install sentence-transformers
python scripts/train_semantic.py --name sem_s1 --init_delta results/runs/m3_clf/step-05000.pt --sem_mode col_only
python scripts/eval_semantic.py --ckpts official S1=results/runs/sem_s1/step-00400.pt
```

---

## 仓库结构

```text
OmniTabICL/
├── omnitabicl/
│   ├── model_wrapper.py        # MissTabICL 主干（积木 1–4、84 层 QKV/Out/FFN LoRA、impute()）
│   ├── missing_prior.py        # 纯 PyTorch 版 Kumo 4 类缺失先验 + LimiX-2 完形掩码
│   ├── semantic.py             # 阶段 B SemanticAdapter 与样本量自适应门控
│   ├── inference.py            # 保留 NaN 的预处理与 FP32 Latin 集成推理器
│   └── eval_data.py            # TabArena v0.1 / OpenML 评测数据加载器
├── scripts/
│   ├── train_post.py           # 阶段 A 持续后训练（支持在线 graph_scm 与 --prior_cache）
│   ├── eval_miss.py            # Fast（9 分类 / 4 回归）与 Full（25 分类 / 11 回归）及填补评测
│   ├── train_semantic.py       # 阶段 B 跨数据集元训练脚本
│   ├── eval_semantic.py        # 阶段 B 未见 8 数据集少样本与缺失联合评测
│   ├── eval_xgb_full.py        # XGBoost 原生 NaN 36 数据集基线评测
│   ├── build_benchmark_suite.py# 下载并缓存 36 个 TabArena v0.1 数据集
│   ├── gen_prior_cache.py      # 多线程本地 graph_scm 先验缓存生成器
│   ├── compare_results.py      # 自动生成含 Wilcoxon p 值的 Markdown 对比表
│   ├── plot_results.py         # 论文级可视化出图
│   ├── run_local_rehearsal.py  # 本地 8 GB 显存 CRN 对照预演脚本
│   └── run_cloud_ablations.sh  # 支持断点续跑的云端 5,000 步 M1->M4 一键消融脚本
├── tests/
│   └── test_smoke.py           # 5 项端到端单元测试
└── results/                    # 基线记录、云端评测 JSON、汇总表与图表
```

---

## 路线图

- [x] **阶段 A（工程验证 + 云端 5,000 步正式消融）**：完成零初始化 `MissTabICL`（积木 1–4 + 84 层 QKV LoRA）、36 数据集 TabArena 评测体系、4 组 5,000 步 4090 正式消融、1k–5k 步数扫描、`-13.4%` 零样本填补与三层注意力可解释性分析。
- [x] **阶段 B（语义理解适配器）**：完成零初始化双通道 `SemanticAdapter` 与样本量自适应门控（`omnitabicl/semantic.py`）、MiniLM vs BGE-small 对比及列/格通道消融，在 8 个未见 TabArena 数据集上取得 **Few-Shot 16 `+0.0223`** 与 **Few-Shot 32 `+0.0208`** ROC-AUC 提升。

---

## 致谢与许可

基于 [TabICLv2](https://github.com/soda-inria/tabicl) 构建，架构思路参考 NVIDIA Kumo Tabular、LimiX-2 与 Google TabFM，评测基准基于 [TabArena](https://tabarena.ai/)。采用 [MIT License](LICENSE) 开源。
