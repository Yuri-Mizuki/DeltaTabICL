# DeltaTabICL

**面向 TabICLv2 的权重兼容型持续后训练：缺失值适应、测试期漂移与零样本填补**

[English](README.md) | [中文说明](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Delta%20Weights-yellow.svg)](https://huggingface.co/Yuri-Mizuki/DeltaTabICL)

> **DeltaTabICL** 通过**严格零初始化的轻量持续后训练（核心增量权重仅 2.73–2.80 MB）**升级冻结的 **TabICLv2 (28M)**，保证第 0 步与原版数学等价（`max_abs_diff < 2.3e-5`）并在紧密置信区间内保持干净表精度（`95% CI [-0.0001, +0.0017]` nRMSE）。
>
> 在 **36 个 TabArena 真实数据集**（25 分类 + 11 回归）与 **18 个独立 OpenML 诊断数据集**上，受控消融确立了三条核心实证发现：
> 1. **零初始化 PEFT 以 1/40 参数量追平全参微调**：2.73 MB rank-8 LoRA + `NaN` 入口（**M1**）在全部 4 种对称缺失机制上取得 Holm 校正显著回归增益（`p_Holm ≤ 0.0068`），零样本泛化至分布外多变量 Logistic MAR（`p ≤ 0.0068`），并以 1/40 可训练参数追平 29.2M 全参微调（**Full-FT**，117 MB；四机制配对检验 `p ≥ 0.10`），同时避免了 Full-FT 在测试期漂移下无效的问题。
> 2. **非对称 Query 侧掩码驱动 MCAR 与非 MCAR 抗漂移，CCMM 独立解锁零样本填补**：在*测试期缺失漂移*（干净训练 → 缺失测试）下，仅在训练期对 query 行额外施加零参数 15% 随机掩码（**M1+QueryMask15**，2.73 MB）即贡献了几乎全部抗漂移收益——不仅在 MCAR（`asym_test_mcar_50`：**`-14.3%` 回归 nRMSE**，`p=0.0020`；**`-19.6%` 分类 Log-Loss**，`p<1e-4`）上显著领先，还零重训泛化到 Block、MNAR 截尾与标签相关 MNAR 三种非 MCAR 漂移（`p_Holm ≤ 0.0049` 回归，`p_Holm ≤ 0.0016` 分类 Log-Loss），全面超越缺失增强调参 GBDT、TabPFNv2、先填补再预测管线，乃至零训练 Oracle 上下文丢弃对照（`B0 ctx-drop 50%`，回归 nRMSE `p=0.032`、分类 AUC `p=0.034`）。挂载 **CCMM**（**M1+CCMM**，2.80 MB）则独立解锁毫秒级单次前向零样本填补 `impute()`（较均值降低 8.2%–13.4% RMSE，单表 21.6–40.8 ms，比 MissForest 快 9–18×）。
> 3. **关键工程陷阱与警示性负结果**：`bfloat16` 混合精度在重复均值填充下会触发严重注意力坍塌（官方冻结 TabICLv2 在 `GiveMeSomeCredit` 上 AUC 从 `0.7940` 暴跌至 `0.4417`）；类别列 `-1` 缺失编码必须避免被数值均值覆盖；两阶段“先填补再预测”与 2-pass 自填补在 MNAR 上系统性有害；显式三层层次化缺失注意力（**HierAttn**）带来 `+20.3%` SDPA 延迟却未提供显著漂移增益。最后，在 18 个独立 OpenML 表上的诊断实验表明，0.76 MB MiniLM 列名适配器在 `FS-16` 上看似正向的 `+0.0117` 增益在随机打乱（`+0.0119`）与全零输入（`+0.0126`）对照下完全复现（重训打乱版达 `+0.0149`），本质上是真实表偏置残差而非列名词汇语义。

---

## 部署选型指南

| 变体 | 增量体积 | 推理延迟 vs B0 (`1000×20`) | 推荐场景 |
|---|---:|---:|---|
| **`M1`**（LoRA + `NaN` 入口） | **2.73 MB** | `+8.0%`（合并后 `≈0%`） | 纯对称缺失最优精度 & 最低延迟 |
| **`M1+QueryMask15`**（+15% query 掩码，无 CCMM） | **2.73 MB** | `+8.0%`（合并后 `≈0%`） | **最简、零额外参数的抗测试期缺失漂移配方** |
| **`M1+CCMM`**（+CCMM 头，无 HierAttn） | **2.80 MB** | `+7.5%`（同会话测速） | **兼顾抗漂移与零样本 `impute()` 的低延迟统一默认方案** |
| **`M3` / `M4`**（+HierAttn / +Fourier） | 2.81–2.86 MB | `+30.4%` / `+32.5%` | 最强连续特征零样本填补（`M4`: `-13.4%` RMSE）；消融扩展 |
| `S1_ext_B0` / `S1_ext`（诊断性负结果） | 0.76 / 3.57 MB | `+54.1%`（`S1_ext`） | 仅作负结果诊断分析（见论文 Section 5.1，不建议部署） |

---

## 核心实验结果（36 个 TabArena 数据集，5 折交叉验证）

### 1. 测试期缺失漂移（`asym_test_mcar_50`：干净训练 → 50% MCAR 测试）

| 模型 | 增量体积 (MB) | 回归 nRMSE (↓, 11) | 分类 AUC (↑, 25) | 分类 Log-Loss (↓, 25) | 分类 Brier (↓, 25) | `TF_row` 余弦偏移 (回归/分类 ↓) |
|---|---:|---:|---:|---:|---:|---|
| 官方 TabICLv2 (`B0`) | 0.00 | 0.8707 | 0.7264 | 0.5533 | 0.3385 | 0.2115 / 0.2616 |
| XGBoost-Tuned + MeanImp | — | 0.8535 | 0.7233 | 0.5334 | 0.3149 | — |
| XGBoost-Tuned + MissAug | — | 0.7772 | 0.7444 | 0.4591 | 0.2845 | — |
| LightGBM-Tuned + MissAug | — | 0.7776 | 0.7444 | 0.4619 | 0.2855 | — |
| TabPFNv2（原生 NaN） | — | 0.8592 | 0.7240 | 0.5312 | 0.3260 | — |
| *TabPFN-v3（233 MB，回归参考）* | *233* | *0.7580* | — | — | — | — |
| Full-FT（29.2M 全参微调） | 117.0 | 0.8759 (`p=.831`) | — | — | — | 0.2126 / — |
| `M1`（LoRA + `NaN` 入口） | 2.73 | 0.8585 | 0.7328 | 0.5408 | 0.3336 | 0.2067 / 0.2526 |
| `M2`（+HierAttn） | 2.74 | 0.8499 | 0.7486 | 0.5033 | 0.3126 | 0.1841 / 0.2366 |
| **`M1+QueryMask15`（无 CCMM）** | **2.73** | **0.7459 (`-14.3%`)** | **0.7660** | **0.4447 (`-19.6%`)** | **0.2805** | **0.1561 / 0.2029** |
| **`M1+CCMM`（无 HierAttn）** | **2.80** | **0.7450 (`-14.4%`)** | 0.7652 | 0.4471 (`-19.2%`) | 0.2820 | 0.1557 / 0.2172 |
| **`M3`（+HierAttn+CCMM, 3-seed）** | 2.81 | `0.7471 ± .0017` | **`0.7690 ± .0009`** | **`0.4373 ± .0008`** | **`0.2754 ± .0005`** | **0.1271 / 0.1768** |

> **因果结论**：`M1+QueryMask15`（零额外参数）与 `M1+CCMM` 在紧密 95% 配对 Bootstrap 置信区间内统计等价（回归 nRMSE `[-0.0012, +0.0031]`；分类 Log-Loss `[-0.0057, +0.0005]`），直接证明非对称 query 侧掩码才是抗漂移鲁棒性的核心原因。

### 2. 对称缺失与分布外 Logistic MAR 泛化（11 回归数据集，nRMSE ↓）

| 模型 | Clean | MCAR 30% | Block 30% | MNAR 截尾 | MNAR 标签相关 | 4 机制平均 Δ | 分布外 MAR 30% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方 TabICLv2 (`B0`) | **0.4519** | 0.6619 | 0.6464 | 0.6017 | 0.5473 | — | 0.6387 |
| B0 + MissInd（零训练拼接） | **0.4519** | 0.6618 | 0.6463 | 0.5986 | 0.5421 | `-0.0021` | — |
| TabPFNv2（原生 NaN） | 0.4625 | 0.6602 | 0.6457 | 0.6118 | 0.5494 | `+0.0025` | — |
| XGBoost / LightGBM（调参） | 0.499 / 0.500 | 0.683 / 0.686 | 0.675 / 0.676 | 0.621 / 0.620 | 0.577 / 0.579 | `+0.025 ~ +0.026` | 0.668 / 0.671 |
| Full-FT（29.2M, 117 MB） | 0.4523 | 0.6500 (`p=.001`) | 0.6416 (`p=.010`) | 0.5973 (`p=.005`) | **0.5364** (`p=.005`) | `-0.0080` | — |
| **`M1`（LoRA+NaN, 2.73 MB）** | 0.4528 | 0.6498 (`p=.002`) | **0.6407 (`p=.002`)** | **0.5949 (`p<.001`)** | 0.5373 (`p=.007`) | **`-0.0087`** | 0.6315 (`p=.002`) |
| `M1+QueryMask15`（2.73 MB） | 0.4535 | 0.6490 (`p=.003`) | 0.6431 (`p=.054`) | 0.6005 (`p=.638`) | 0.5406 (`p=.148`) | `-0.0060` | — |
| `M1+CCMM`（2.80 MB） | 0.4538 | 0.6489 (`p=.005`) | 0.6436 (`p=.054`) | 0.6008 (`p=.577`) | 0.5406 (`p=.175`) | `-0.0059` | **0.6314 (`p=.007`)** |
| `M4`（+Fourier, 2.86 MB） | 0.4537 | **0.6483 (`p=.007`)** | 0.6413 (`p=.024`) | 0.5992 (`p=.413`) | 0.5427 (`p=.638`) | `-0.0065` | 0.6324 (`p=.005`) |

- **两阶段“先填补再预测”在 MNAR 上全面退化**：KNNImputer (`+0.0397`)、MICE (`+0.0118`)、MissForest (`+0.0174`, 每折额外 `+1.65s`) 预处理后再喂给冻结 `B0` 均拉低 4 机制均值，而单次前向 `DeltaTabICL M1` 在全部 4 种机制上 Holm 校正显著胜出（`p_Holm ≤ 0.0068`）。
- **6,000 行大表零重训外推**：`M1` 保持 `-0.0098` MCAR 与 `-0.0058` MNAR 标签相关优势（领先 LightGBM `-0.0558`）。

### 3. 零样本填补与列名语义适配器的警示性负结果

- **单次前向零样本填补 `impute()`（30% MCAR）**：`M1+CCMM` / `M3` / `M4` 较均值填充降低 **8.2%–13.4%** 标准化 RMSE，单表耗时 **21.6–40.8 ms**（比 MissForest 快 9–18×，且避免了 MICE 在共线性表上的数值发散）。
- **警示性负结果（`SemanticAdapter`，18 个独立 OpenML 数据集）**：带平滑衰减 $w(N)=(1+(N/128)^2)^{-1}$ 的 0.76 MB MiniLM 列名适配器（`S1_ext_B0`）在 `FS-16` 上看似提升 `+0.0117` AUC（`p_raw=0.043`, `p_Holm=0.173`），但随机打乱列名嵌入（`+0.0119`）、全零输入（`+0.0126`）以及用打乱嵌入重训（`+0.0149, p_Holm=0.031`）等阴性对照均追平甚至超过真实列名，且完全复现了 `FS-64` 下 `tic-tac-toe` 的性能暴跌（`-0.273` vs `-0.276`）。结论：评估真实表训练的语义适配器时必须加入打乱/全零输入对照。

<p align="center">
  <img src="paper/figures/fig_architecture.png" width="94%" alt="DeltaTabICL 双阶段架构图" />
</p>
<p align="center">
  <img src="paper/figures/fig_stress_and_shift.png" width="94%" alt="缺失率扫描与测试期缺失漂移对比图" />
</p>

---

## 快速上手

### 1. 安装依赖与运行全部 10 项单元测试
```bash
pip install -r requirements.txt
python tests/test_smoke.py
python tests/test_semantic.py
```
> 首次运行会自动通过 `huggingface-hub` 拉取官方 TabICLv2 权重（`jingang/TabICL`，国内环境可设置 `export HF_ENDPOINT=https://hf-mirror.com`）。

### 2. 训练阶段 A 核心配方
```bash
# M1（对称缺失默认方案，2.73 MB）
python scripts/train_post.py --name m1_reg --task reg --steps 5000 \
  --seq_len 1024 --max_features 64 --batch_size 32 --micro_batch_size 4 \
  --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --miss_prob 0.70 --no_hier_attn --no_ccmm

# M1+QueryMask15（零额外参数抗测试期漂移默认方案，2.73 MB）
python scripts/train_post.py --name m1_qmask_reg --task reg --steps 5000 \
  --seq_len 1024 --max_features 64 --batch_size 32 --micro_batch_size 4 \
  --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --miss_prob 0.70 \
  --ccmm_extra_prob 0.15 --force_query_extra_mask --no_hier_attn --no_ccmm

# M1+CCMM（低延迟抗漂移 + 零样本 impute() 统一方案，2.80 MB）
python scripts/train_post.py --name m1c_reg --task reg --steps 5000 \
  --seq_len 1024 --max_features 64 --batch_size 32 --micro_batch_size 4 \
  --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --miss_prob 0.70 \
  --ccmm_extra_prob 0.15 --ccmm_weight -1 --no_hier_attn
```

### 3. 评测与复现论文图表
```bash
python scripts/eval_miss.py --ckpt results/runs/m1_reg/step-05000.pt --task reg --suite full --n_estimators 4
python scripts/eval_ccmm_rep_shift.py
python scripts/eval_mar_generalization.py
python scripts/make_paper_figures.py
python scripts/make_stress_figure.py
```

---

## 仓库结构

```text
DeltaTabICL/
├── deltatabicl/                 # 核心 Python 包
│   ├── model_wrapper.py         # MissTabICL（LoRA、NaN 入口、CCMM、可选 HierAttn/Fourier、impute()）
│   ├── missing_prior.py         # Kumo 风格 4 家族缺失先验 + 非对称 Query 侧掩码
│   ├── semantic.py              # 阶段 B SemanticAdapter 与平滑先验衰减包络 w(N)
│   ├── inference.py             # 保留 NaN 的预处理与严格 FP32 Latin 集成推理器
│   └── eval_data.py             # TabArena v0.1 / OpenML 数据集加载器
├── scripts/                     # 训练、评测、因果对照与论文出图脚本
│   ├── train_post.py            # 核心持续后训练（M0-M4、M1+QueryMask15、M1+CCMM、Full-FT）
│   ├── eval_miss.py             # 主对称缺失与漂移评测脚本
│   ├── eval_asym_nonmcar.py     # 非 MCAR 测试期漂移评测（Block、MNAR 截尾、MNAR 标签相关）
│   ├── eval_semantic_controls.py# SemanticAdapter 打乱/全零阴性对照脚本
│   └── launchers/               # 多组消融与多种子批量运行 Shell 脚本
├── tests/                       # 10 项单元测试（Step-0 等价、梯度流、增量重载、impute()）
├── paper/                       # TMLR / arXiv LaTeX 源码（`main.tex`、`tmlr_blind.tex`）与矢量图
└── results/                     # JSON 评测产物、Markdown 汇总表与图表
```

---

## 致谢与许可

基于 [TabICLv2](https://github.com/soda-inria/tabicl) 构建，评测基准基于 [TabArena](https://tabarena.ai/) 与 [OpenML-CC18](https://www.openml.org/)。采用 [MIT License](LICENSE) 开源。
