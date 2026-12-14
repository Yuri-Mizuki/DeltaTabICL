# MissTabICL 完整改造图纸：四家顶会融合 + 原创三级缺失感知注意力

> 项目目录：`tabicl_miss_ccmm/`
> 基座权重：官方 `TabICLv2`（28M 参数，本地缓存已就绪：分类+回归两个权重都有）
> 四家融合 + 原创：
> - **INRIA TabICLv2**（`tabicl/`）：三段式主干架构 + 模块化合成数据引擎 `graph_scm`
> - **NVIDIA Kumo Tabular**（`structured-data-models/`）：4 类真实挖洞机制 + 入口 `NaN-aware` 空格感知分支
> - **清华 LimiX-2**（`论文/LimiX-2.pdf`）：CCMM 完形填空稠密监督目标 + 零样本缺失填补
> - **Google TabFM**（`tabfm/`）：可学习 Fourier 残差频谱编码（专攻连续数值/回归精度）
> - **【原创核心】三级分层缺失感知注意力（Hierarchical Missingness-Aware Attention）**：贯穿 `TF_col → TF_row → TF_icl` 三级注意力的逐头可学习缺失偏置（全部零初始化，100% 兼容官方 28M 权重）

---

## 一、先用大白话搞懂：原版 TabICLv2 为什么怕“缺失值”？

翻完源码后，我们直接抓到了原版 TabICLv2 的**两处实锤硬伤**：

1. **平时刷的练习题里，从来没见过空格（`NaN`）**
   在 `tabicl/src/tabicl/prior/_graph_scm.py:167-169` 里，原版写死了这么一段代码：
   ```python
   if torch.any(torch.isnan(X)) or torch.any(torch.isnan(y)):
       X = torch.zeros_like(X)       # 整张表作废清零！
       y = torch.full_like(y, -100.0)
   ```
   意思是：TabICLv2 预训练时刷了 3500 万张表，**但凡有一格是空的，整张表直接扔掉**。所以它根本没学过“空格代表什么”。

2. **考试遇到空格时，直接拿“列平均值”悄悄糊弄过去**
   在 `tabicl/src/tabicl/_sklearn/preprocessing.py:104` 里，遇到数值列有空格时，原版直接调用了 `SimpleImputer()`（用这一列的平均值把空格填上），**却完全不告诉神经网络“这一格原本是空的”**！
   - 举个现实例子：银行表里“逾期金额”这一列，没填的人很可能是**没借过钱（风险极低）**或者**刻意隐瞒（风险极高）**；但原版 TabICLv2 悄悄把它填成了“全表平均逾期金额”，神经网络以为他真的逾期了这么多，**“缺不缺”这个最值钱的信号被直接抹掉了！**

---

## 二、完整架构图：4 块可独立开关的积木（全部零初始化，第 0 步与官方 100% 等价）

核心原则：**加载官方 28M 预训练权重，所有新增分支全部零初始化无痛挂载**，通过 4 块积木逐层消融验证：

```text
原始输入表 X（带着真实的 NaN 空格）
        │
        ▼
【积木 1：数据侧 + 入口空格感知（抄 Kumo）】
  · 训练数据：移植 Kumo 4 类真实挖洞（Random / Structured[Rows,Block,ByTarget,Censoring] / Latent / NearEmpty）
  · 入口处理：① 记下 0/1 缺失地图 M；② 只用“训练行”的列均值临时填补 NaN（防泄露）；
             ③ 过官方 in_linear(X) + 零初始化 nan_lin(M)
             ④ 【积木 4（可选）：+ 零初始化 TabFM 残差 Fourier 频谱编码（对缺失格置 0）】
        │
        ▼
【积木 2（原创核心）：三级分层缺失感知注意力】
  ① 列级 TF_col（3 层 ISAB）：
     给诱导点压缩注意力加逐头可学习缺失偏置（零初始化），防止假填补值污染列分布总结
        │
        ▼
  ② 行级 TF_row（3 层行内互看）：
     给特征间注意力加逐头可学习缺失键偏置（零初始化），让不同注意力头分别学会“忽略随机缺失”或“聚焦信息性缺失”
        ├──────────────────────────────┐
        ▼                              ▼
   TF_row 末层压成 4 个 CLS       【积木 3：CCMM 完形填空头（抄 LimiX-2）】
        │                            挂在 TF_row 前 2 层特征格子后：LN -> Linear(128->128) -> GELU -> Linear(128->3)
        ▼                            · 训练时：只对被遮住的格子算 Huber 重建 Loss（稠密监督）
  ③ 样本级 TF_icl（12 层 ICL）：      · 预测标签时：不执行，零额外推理耗时
     计算每行的完整度摘要 [缺失率, 缺失率², 是否有缺失]：   · 额外能力：直接支持零样本缺失值填补 impute()！
     · 零初始化投影加到行向量上；
     · 零初始化逐头偏置加到样本间注意力上（让测试行更信任完整度高的训练参考行！）
        │
        ▼
   预测最终标签 y（分类 / 回归）
```

---

## 三、对照源码：4 块积木分别对应哪几个模块？

| 积木 | 来源 | 我们的实现文件 | 独立开关 | 说明 |
|---|---|---|---|---|
| **积木 1：Kumo 4 类挖洞 + `NaN-aware` 入口 + LoRA** | Kumo (`sdm/prior/tabular/transform/missing/`, `cell_embedding.py`) | `missing_prior.py` + `model_wrapper.py` | `use_nan_embed=True`, `lora_rank=8` | 零初始化 `nan_lin` + 仅训练行均值填补 + 全链路轻量 LoRA |
| **积木 2：三级分层缺失感知注意力** | **原创**（利用 `layers.py` 原生 `attn_mask` 支持） | `model_wrapper.py` (`HierMissingAttn`) | `use_hier_attn=True` | `TF_col` / `TF_row` / `TF_icl` 三级逐头零初始化偏置 + 行完整度编码 |
| **积木 3：CCMM 完形填空头 + 填补** | LimiX-2 (§3) | `model_wrapper.py` (`CCMMHead`) | `use_ccmm=True`, `ccmm_weight=0.5` | 接在 `tf_row.blocks[:-1]` 特征格子上；含 3 路分组平均 `impute()` |
| **积木 4：TabFM 残差 Fourier 频谱编码** | TabFM (`model.py:1489`) / Kumo | `model_wrapper.py` (`ResidualFourierEmbed`) | `use_fourier=True`, `num_freqs=16` | 可学习 sin/cos 频率展开 + 零初始化投影，专攻连续数值与回归 |

---

## 四、简历级消融实验矩阵（6 组递进对照，每一块积木都有独立证据）

| 组别 | 配置 | 要证明什么？ |
|---|---|---|
| **B0（原始基线）** | 官方原版 TabICLv2（冻结） | 起点分数（已实测：30% 缺失分类掉 4–6 点 AUC、回归误差暴涨 43–60%） |
| **B1（强对照）** | XGBoost（原生 NaN）+ TabICLv2 粗暴拼 0/1 缺失列 | 已实测：拼 0/1 列在 MCAR/Block 反而掉点，证明必须原生建模 |
| **M1（积木 1）** | 官方权重 + Kumo 4 类挖洞 + `NaN-aware` 入口 + LoRA | 验证入口空格感知 + 缺失先验的基础收益 |
| **M2（+ 积木 2，原创核心）** | M1 + **三级分层缺失感知注意力**（`TF_col/row/icl`） | 验证全链路缺失感知注意力是否显著强于仅改入口 |
| **M3（+ 积木 3）** | M2 + **LimiX-2 CCMM 完形填空头** | 验证稠密监督对预测的增益 + 汇报**零样本缺失填补 RMSE/MAE** |
| **M4（+ 积木 4，完整版）** | M3 + **TabFM 残差 Fourier 频谱编码** | 重点验证回归任务 nRMSE 是否进一步大幅下降 |

---

## 五、摸底体检结果（Step 1 实测数据）

> 由 [probe_missingness.py](file:///d:/project/TabModelResearch/tabicl_miss_ccmm/probe_missingness.py) 在本机 RTX 4060 实测（5 折 CV，`n_estimators=4`，原始 JSON 见 [missingness_baseline_probe.json](file:///d:/project/TabModelResearch/tabicl_miss_ccmm/results/missingness_baseline_probe.json)）。

### 5.1 分类摸底（9 个 TabArena 数据集，ROC-AUC 越高越好）

| 缺失场景 | 官方 TabICLv2 | TabICLv2 + 粗暴拼 0/1 缺失列 | XGBoost（原生 NaN） | 相对 `clean` 掉点（TabICLv2） |
|---|---:|---:|---:|---:|
| `clean`（无额外缺失） | **0.8268** | 0.8268 | 0.7922 | — |
| `mcar_30`（30% 随机缺失） | 0.7729 | 0.7685 (**−0.0044 变差**) | 0.7562 | **−0.0539**（bACC 掉 8.8%） |
| `block_30`（30% 块状缺失） | 0.7842 | 0.7830 (**−0.0012 变差**) | 0.7465 | **−0.0426** |
| `mnar_censor_30`（30% 尾部截断） | 0.7651 | 0.7700 (**+0.0049 变好**) | 0.7407 | **−0.0617** |
| `mnar_informative_30`（标签相关缺失） | 0.9402 | 0.9510 (**+0.0108 变好**) | 0.9316 | 缺失本身含强信号 |

### 5.2 回归摸底（4 个 OpenML 数据集，nRMSE 越低越好）

| 缺失场景 | 官方 TabICLv2 | TabICLv2 + 粗暴拼 0/1 缺失列 | XGBoost（原生 NaN） | 相对 `clean` 误差暴涨（TabICLv2） |
|---|---:|---:|---:|---:|
| `clean`（无额外缺失） | **0.4224** | 0.4224 | 0.5248 | — |
| `mcar_30`（30% 随机缺失） | 0.6770 | 0.6753 (−0.0017) | 0.7443 | **+60.3%**（+0.2546） |
| `block_30`（30% 块状缺失） | 0.6044 | 0.6063 (**+0.0019 变差**) | 0.6759 | **+43.1%**（+0.1820） |
| `mnar_censor_30`（30% 尾部截断） | 0.6151 | 0.5881 (**−0.0270 大降**) | 0.6601 | **+45.6%**（+0.1927） |
| `mnar_informative_30`（标签相关缺失） | 0.5973 | 0.5938 (−0.0035) | 0.6502 | **+41.4%**（+0.1749） |

> 典型单表亮点：在回归 `mnar_censor_30` 上，`openml-elevators` 仅仅靠拼 0/1 缺失列就从 `0.6040` 直降到 `0.5191`（误差直降 **14%**）；在分类 `mcar_30` 的 `task363613` 上，官方 TabICLv2 暴跌到 `0.5572`，反被原生支持 NaN 的 XGBoost（`0.6344`）反超 **+0.0772**。

### 5.3 这组摸底数据直接证实了我们的 3 个核心研究动机

1. **痛点足够大（彻底告别 0.002 噪声困境）**：30% 缺失就能让官方 TabICLv2 分类掉 **4.3–6.2 个点 AUC**、回归误差暴涨 **43%–60%**，实验信号量非常大；
2. **“缺不缺”本身就是金矿**：在 `mnar_censor_30` 和 `mnar_informative_30` 上，哪怕只粗暴拼 0/1 缺失列，分类就能白捡 `+0.0108 AUC`、回归误差直降 `-0.0270 nRMSE`——说明原版 `SimpleImputer` 把宝贵的缺失信号白白扔掉了；
3. **为什么不能靠“拼 0/1 缺失列”草草了事？** 在 `mcar_30` 和 `block_30` 上，粗暴拼列把特征维数翻倍、塞进噪声列并打乱 3 列分组，反而让分类掉了 `-0.0044`（单表最高掉 `-0.0292`）、回归 `block_30` 变差。这正好证明了**方案 A（不增列数的原生 `NaN-aware` 嵌入 + Kumo 4 种缺失先验 + LimiX-2 CCMM 完形填空重建）**的必要性！

---

## 六、推理与后训练的关键避坑发现（全部实测验证）

1. **数值/类别分离的缺失还原法**（`inference.py`）：
   - `PreprocessingPipeline` 里的 `PowerTransformer` 和 `OutlierRemover` 不接受 `NaN`；
   - **数值列**：先记下缺失掩码 `M`，照常跑标准化后把数值列缺失处还原为 `NaN`，再由模型内部用**仅限训练行**的均值临时填补并触发 `nan_lin` + `HierMissingBias`；
   - **类别列**：`OrdinalEncoder` 已经把缺失编码为界外值 `-1`（在高基数类别表如 `task363613` 上非常关键），**保留 `-1` 不覆写为均值**，同时把布尔掩码 `M` 显式传给 `nan_lin` + `HierMissingBias` —— 兼顾两边优势！
2. **FP32 数值精度陷阱**：实测 `bf16` 混合精度在存在大量均值填补重复值时会导致 TabICLv2 注意力严重退化（`task363673` `block_30` AUC 从 `0.794` 跌到 `0.442`），因此推理与后训练均默认纯 **FP32**（峰值显存仍仅 ~650 MB）。
3. **差分学习率（Differential LR）**：新挂载的零初始化分支（`nan_lin` / `hier_bias` / `ccmm_head` / `fourier_embed`）使用 `10×` 学习率（`1e-3`），而 LoRA 保持温和学习率（`1e-4`），让新模块快速成长的同时保护干净表零样本能力。
