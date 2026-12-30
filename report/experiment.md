# 自监督视觉表征在低秩适配中的保留与变化

**GitHub 公开仓库**　<https://github.com/Truman-min-show/ssl-representation-lab>　·　[项目导读](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/guide.pdf)　·　[下载实验报告](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/experiment.pdf)

**项目一第一小组**　延续[实验初稿](https://github.com/Truman-min-show/ssl-representation-lab/pull/25)，按[运行来源表](run-sources.md)逐项列出观测与可比范围。四个预训练包与两项从头训练的基线共 18 项，另有三项基于训练或验证数据的补充分析。

[独立实验总表](../audit/observed.csv) · [R16 与 R8 差值](../audit/rank.csv) · [测试正误配对](../audit/test-pairs.csv) · [训练前假设校验](../audit/validation.md)

## 摘要与引言

### 摘要

我们在两套数据上比较 SimCLR 与 MAE 的 ViT-B/16 检查点。两个检查点的均匀性（Uniformity）及类内外余弦距离比的排序均随数据集反转。在每个数据集上，两项数值更低的检查点反而有更低的线性探针验证准确率。四组线性探针保留了冻结骨干的平均范数与配对方向。八组 LoRA 均提高了末轮验证 Top-1，也产生了明显的方向漂移。四个包中，R16 相对 R8 均有更大的方向漂移，末轮验证准确率在三包上升、一包下降。从头训练的验证 Top-1 在 CIFAR-100 和 ImageNet-mini 上分别为 36.25% 与 5.68%，均低于同一划分上的线性探针。

### 引言

SimCLR 将同一图像的两种增强视图配为正例，用对比损失使投影后的正例相对接近。MAE 隐去部分图像块，通过重建缺失像素学习表征。二者训练时的目标空间不同，下游评估都使用整图输入及分类头前的 CLS 表征。[文献综述](../review/literature.md) [1, 2]

在下游分类任务中，线性探针（LP）冻结预训练骨干，仅训练分类头。低秩适配（LoRA）也冻结原始骨干权重，并通过可训练的低秩增量改变骨干输出。相近的准确率可能对应不同的表征几何，因此本实验结合分类指标、样本方向漂移和主子空间重叠度，考察下游适配对预训练表征的影响。

- **RQ1**　MAE 与 SimCLR 检查点的原始 CLS 表征在增强一致性、整体分散度、类内外距离和谱能量上有何差别？
- **RQ2**　LP 训练后的平均方向漂移和平均范数相对误差是否都处于预设容差内？
- **RQ3**　以各自的原始特征（raw）为参照，两种秩的 LoRA 是否都比 LP 产生更大的平均方向漂移？各方法的主子空间重叠度如何变化？
- **RQ4**　LoRA 秩 16 与秩 8 的漂移之差在不同数据集和检查点上是否同向？两秩的分类指标与能量谱有何变化？

SimCLR 的投影前后评估 [1] 和 MAE 的冻结与解冻对照 [2] 为分析分类表现提供了参照。LoRA 对权重增量施加秩约束 [4]，本实验据此考察两个指定秩下的输出变化。Munia 等发现，CIFAR-10 上 SimCLR 的分阶段训练与联合训练的准确率排序随标注比例变化 [11，附录 C 表 2]。本实验关注固定标注划分和预训练起点下的适配方式。

## 实验设置

### 统一比较单位

CIFAR-100 记作 `cf`，ImageNet-mini 记作 `im`。四个预训练实验包 `cf_mae`、`cf_simclr`、`im_mae` 和 `im_simclr` 均包含 raw、LP、LoRA 秩 8（R8）和 LoRA 秩 16（R16）。主表和假设判定采用末轮验证结果，最终分类评估使用保留的测试集。相同运行的结果与复核证据只计一次。

### 数据与输入

| 数据或输入 | 组内设置 | 复现依据 |
| --- | --- | --- |
| `cf` | CIFAR-100 全量分层重划，每类训练、验证、测试各 480、60、60 张。经 12 次同标签交换，完全相同的 RGB 像素组均留在训练集。总量为 48,000 / 6,000 / 6,000，修订划分摘要以 `f4546208` 开头。 | [来源记录](../docs/sources.md) · [版本锁](../lock.json) |
| `im` | `im04` 从 `mlnomad/imagenet-1k-224` 固定版本的前六个训练分片选取 1,000 类，沿用每类 80 / 10 / 10 的划分。总量为 80,000 / 10,000 / 10,000，统一索引摘要以 `988fc2da` 开头。 | [复现说明](../tools/im04/README.md) · [版本锁](../lock.json) |
| 整图特征 | 将 RGB 整图双三次缩放至 224×224，按 ImageNet 统计量归一化，提取分类头前的 768 维 CLS 特征，按样本 ID 校验对齐。 | [运行说明](../docs/run.md#方法和输出) · [指标说明](../docs/metrics.md) |
| 双视图 | 统一工程根据种子 42、样本 ID 和视图名固定生成裁剪与翻转，增强视图用于计算 Alignment。 | [运行说明](../docs/run.md#方法和输出) |

### 检查点与适配方式

两种骨干均为 ViT-B/16。MAE 使用 `timm/vit_base_patch16_224.mae` 的预训练编码器，无掩码提取整图特征。SimCLR 使用 Meta 在 SLIP 项目发布的纯 SimCLR 检查点，在 YFCC15M 上预训练 25 轮。两份权重已按文件摘要登记并复验。[来源记录](../docs/sources.md) · [版本锁](../lock.json)

统一配置使用 AdamW、权重衰减 `0.01`、有效批量 `128` 和 FP32。raw 组执行两次独立推理以确定数值容差。LP 用缓存的训练特征训练分类头 30 轮，学习率为 `0.001`，结束后独立提取验证特征。R8 和 R16 在 12 层注意力的联合 QKV 投影注入 LoRA，缩放 `α/r = 1`，微批量 `8`、累积 `16` 次，以 `0.0005` 联合训练适配器和分类头 20 轮。两个随机基线从随机初始化出发，以 `0.0003` 全参训练 30 轮。LP 和两种 LoRA 的漂移均以同一检查点在同一验证集上的 raw 特征为参照。[冻结配置](../config/experiment.json) · [运行说明](../docs/run.md#方法和输出)

ImageNet-mini 上 SimCLR 的独立实验沿用相同的 `im04` 验证集和 SimCLR 权重。其 LoRA 分别注入 Q 和 V，K 保持冻结，采用 FP16 混合精度训练，微批量 `64`、累积 `2` 次。LP 训练和所有评估采用 FP32。该组使用独立的双视图增强与绘图选样，降维图取同一批 200 张验证图像。统一工程的图取 2,000 张。漂移、秩差和 Alignment 按各自实现解读。[SimCLR 运行设置](../contributions/04/README.md) · [统一工程复核记录](../status/03.md)

ImageNet-mini 上的 MAE 在 `b561d96` 上执行独立 `trial`，早于统一版本锁。沿用 `im04` 和联合 QKV、FP32 配置，图中每类取两张验证图像。两种方案的 LoRA 可训练适配器参数量在 R8、R16 下分别为 294,912 和 589,824，另加 769,000 个分类头参数。SimCLR 分别训练 Q、V 两组低秩映射，MAE 的 Q、K、V 共用一个低秩输入映射。两组参数预算相同，允许改变的投影和共享约束有别。[SimCLR 配置](../contributions/04/README.md) · [MAE 配置](../contributions/06/README.md)

CIFAR-100 两组使用 `770b6f3` 的独立 `trial`。分类头有 76,900 个参数，适配器参数量与 ImageNet-mini 的对应秩相同。CIFAR-100 的 SimCLR 两种秩分开执行，计算环境有差异。[MAE 结果](../contributions/02/README.md) · [SimCLR 结果](../contributions/07/README.md)

### 复现记录

在 [#22](https://github.com/Truman-min-show/ssl-representation-lab/pull/22) 发布的 `pr1-v1`，其锁中源码提交为 `8c0a4f2`，发布提交为 `3439a3a`。下表使用独立结果和各运行自身的元数据。旧结果保留实际版本，未回填统一锁。[工程复核](../status/03.md) · [运行说明](../docs/run.md) · [版本锁](../lock.json)

假设判据沿用训练前登记的 v1.0（2026-12-21）。ImageNet-mini 的 SimCLR 独立实验与本组的阶段校验分别保留原始校准值与适用范围。[预设假设](../hypotheses.md) · [ImageNet-mini 阶段复核](../audit/im04-stage.md) · [CIFAR-100 阶段复核](../audit/cf-stage.md)

### 指标与统计口径

令 `x` 为原始 CLS 向量，`z = x / ||x||₂` 为单位化向量。`norm_mean` 取原始向量的平均范数。类内、类间距离分别对同类和异类的无序样本对求均值。欧氏距离使用 `x`，余弦距离使用 `z`，两者均排除自身配对。解读 `ratio_cos = intra_cos / inter_cos` 时同时查看分子和分母。`alignment` 取同一图像两个单位化视图之间的平均平方欧氏距离。`uniformity` 对不同样本对的 `exp(-2 ||z_i-z_j||²)` 求均值后取自然对数。[指标说明](../docs/metrics.md)

`feat_e10` 和 `feat_e50` 分别为中心化特征矩阵前 10、50 个奇异值的平方和占总能量的比例。`head_e10` 对未中心化的 LP 分类头权重计算。方向漂移 `D = 1 - paired_cos`，其中 `paired_cos` 为当前特征与同源 raw 特征按样本 ID 配对后的平均余弦相似度。`overlap10` 衡量两组中心化特征各自由前 10 个右奇异向量张成的子空间的重叠程度。t-SNE 和 UMAP 使用固定样本、种子和类别配色，辅助观察聚类形态。定量分析以全量验证集的高维特征为依据。

## 分类结果与训练曲线

### 表 1　末轮分类与逐轮证据

验证与测试分列。宏 F1、宏 OvR AUC 均为比例。验证峰值后括号列出首次达到该值的轮次，仅供检查训练过程。raw 只有特征提取。点击运行编号可查看实际配置和测试记录。

| 运行编号 | 末轮训练 Top-1 | 验证峰值（轮） | 末轮验证 Top-1 | 验证宏 F1 | 验证宏 AUC | 测试 Top-1 | 逐轮证据 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`cf_simclr_lp`](../contributions/07/cf_simclr_lp/run.json) | 79.80% | 69.45%（26） | 68.68% | 0.685102 | 0.991847 | 68.90% | [曲线](../contributions/07/cf_simclr_lp/curve.csv) |
| [`cf_simclr_r8`](../contributions/07/cf_simclr_r8/run.json) | 97.69% | 80.98%（7） | 79.18% | 0.792295 | 0.995909 | 79.55% | [曲线](../contributions/07/cf_simclr_r8/curve.csv) |
| [`cf_simclr_r16`](../contributions/07/cf_simclr_r16/run.json) | 99.95% | 81.53%（18） | 81.42% | 0.813332 | 0.996246 | 80.48% | [曲线](../contributions/07/cf_simclr_r16/curve.csv) |
| [`cf_mae_lp`](../contributions/02/cf_mae_lp/run.json) | 63.55% | 59.10%（28） | 59.00% | 0.585730 | 0.980267 | 58.58% | [曲线](../contributions/02/cf_mae_lp/curve.csv) |
| [`cf_mae_r8`](../contributions/02/cf_mae_r8/run.json) | 99.33% | 81.75%（10） | 80.25% | 0.802466 | 0.995532 | 79.80% | [曲线](../contributions/02/cf_mae_r8/curve.csv) |
| [`cf_mae_r16`](../contributions/02/cf_mae_r16/run.json) | 99.38% | 81.82%（20） | 81.82% | 0.818248 | 0.995843 | 81.60% | [曲线](../contributions/02/cf_mae_r16/curve.csv) |
| [`im_simclr_lp`](../contributions/04/im_simclr_lp/run.json) | 85.90% | 45.32%（19） | 45.26% | 0.447021 | 0.990354 | 45.54% | [曲线](../contributions/04/im_simclr_lp/curve.csv) |
| [`im_simclr_r8`](../contributions/04/im_simclr_r8/run.json) | 99.99% | 56.42%（6） | 53.97% | 0.536688 | 0.992565 | 53.99% | [曲线](../contributions/04/im_simclr_r8/curve.csv) |
| [`im_simclr_r16`](../contributions/04/im_simclr_r16/run.json) | 97.86% | 56.63%（5） | 53.76% | 0.533594 | 0.991971 | 54.17% | [曲线](../contributions/04/im_simclr_r16/curve.csv) |
| [`im_mae_lp`](../contributions/06/im_mae_lp/run.json) | 62.54% | 48.33%（26） | 48.27% | 0.477703 | 0.987190 | 48.47% | [曲线](../contributions/06/im_mae_lp/curve.csv) |
| [`im_mae_r8`](../contributions/06/im_mae_r8/run.json) | 99.86% | 60.61%（6） | 58.30% | 0.581244 | 0.990141 | 58.02% | [曲线](../contributions/06/im_mae_r8/curve.csv) |
| [`im_mae_r16`](../contributions/06/im_mae_r16/run.json) | 99.98% | 60.72%（7） | 59.20% | 0.589675 | 0.989787 | 59.62% | [曲线](../contributions/06/im_mae_r16/curve.csv) |
| [`cf_random`](../contributions/10/cf_random/run.json) | 97.03% | 36.98%（16） | 36.25% | 0.361046 | 0.915025 | 35.83% | [曲线](../contributions/10/cf_random/curve.csv) |
| [`im_random`](../contributions/10/im_random/run.json) | 99.01% | 7.44%（12） | 5.68% | 0.053028 | 0.802472 | 5.75% | [曲线](../contributions/10/im_random/curve.csv) |

在 CIFAR-100 上，SimCLR 的 LP 在验证集多正确分类 581 张，在测试集多正确分类 619 张。ImageNet-mini 上则是 MAE 的 LP 验证 Top-1 高 3.01 个百分点。两种骨干的预训练来源和预算不同，不能把排序变化直接归因于某一种损失。

CIFAR-100 上的 SimCLR 从 LP 的 68.68% 提高到 R8 的 79.18% 和 R16 的 81.42%，分别增加 10.50 和 12.73 个百分点。CIFAR-100 上的 MAE 从 LP 的 59.00% 提高到 R8 的 80.25% 和 R16 的 81.82%，分别增加 21.25 和 22.82 个百分点。[独立提取与复算](../audit/cf-lp.json)

在 ImageNet-mini 上，在两个检查点上，R8 和 R16 的三项验证指标均高于各自的 LP。SimCLR 的 R8、R16 验证 Top-1 分别提高 8.71、8.50 个百分点，MAE 则提高 10.03、10.93 个百分点。R16 与 R8 的排序依赖指标。SimCLR 的三项验证指标均以 R8 较高，MAE 的 Top-1 和宏 F1 以 R16 较高，宏 OvR AUC 以 R8 较高。

![CIFAR-100 训练和验证准确率](../contributions/01/cf/curve.png)

![两种检查点的训练和验证 Top-1 曲线](../contributions/01/im04/curve.png)

**图 1　逐轮准确率，上图为 CIFAR-100，下图为 ImageNet-mini。** 两幅图的纵轴范围不同。CIFAR-100 的两条 R8 曲线分别在第 7、10 轮达到验证峰值，此后训练准确率继续上升。R16 的 SimCLR 峰值在第 18 轮，MAE 峰值在末轮。后期的验证变化取决于具体运行。ImageNet-mini 上，四条 LoRA 曲线在第 5 至 7 轮达到验证峰值，末轮训练准确率均超过 97%，验证准确率却比峰值低 1.52 至 2.87 个百分点。该分离提示后期可能过拟合。本次统一报告末轮，后续可预先设计早停对照量化回落幅度。

### 随机初始化与全参数训练

每个数据集用相同划分做一次从头训练，沿用 30 轮、批量 128、AdamW、固定学习率 0.0003 及预设末轮选择。两项均在首次更新前保留了整图特征。训练结果使用同一批验证与保留测试图像对照。

![随机初始化的两套监督基线](../contributions/10/curve.png)

**图 1 补充　两套基线的 Top-1 与训练前后能量谱。** CIFAR-100 上，从头训练的验证准确率比 MAE 线性探针的 59.00% 低 22.75 个百分点。ImageNet-mini 上，与 SimCLR 线性探针的 45.26% 相差 39.58 个百分点。这里选取了各数据集上得分较低的线性探针。保留测试集上，四个线性探针也都高于各自的从头训练基线。ImageNet-mini 的验证准确率在第 12 轮达到 7.44%，到第 30 轮降至 5.68%，此时训练准确率已达 99.01%。CIFAR-100 的末轮训练和验证相差 60.78 个百分点。训练图像使用固定整图输入，双视图只用于测量。两条曲线均有过拟合迹象，尤其是每类仅 80 张训练图的千类任务。

随机初始化时，两套验证集的前十个主方向都已解释九成以上方差。ImageNet-mini 从头训练后，特征分布比四组 LoRA 更均匀，验证准确率却只有 5.68%。解释谱集中度和均匀性时，还需考虑类别信息和分类表现。[基线方法与归档](../contributions/10/README.md)

## 原始表征与分类读出

### 两套数据上的原始表征

下表采用本组在各数据集上按同一验证 ID 和 FP32 推理口径复核的数值。最后两列均为 `MAE − SimCLR`，用未舍入值计算再保留六位小数。H1a、H1b 的方向容差均为 10⁻⁶。[CIFAR-100 复核](../audit/cf-stage.md) · [ImageNet-mini 复核](../audit/im04-stage.md)

| 验证集 | Uniformity，MAE / SimCLR | 类内外余弦距离比，MAE / SimCLR | H1a 差值与判定 | H1b 差值与判定 |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-100（6,000 张） | −0.551011 / −0.398185 | 0.716440 / 0.740534 | −0.152826 · 反驳 | −0.024095 · 反驳 |
| ImageNet-mini（10,000 张） | −0.357739 / −0.660903 | 0.779806 / 0.687761 | +0.303164 · 支持 | +0.092045 · 支持 |

两项预测的判定均随数据集反转。CIFAR-100 上，MAE 的类内和类间余弦距离分别为 0.124300 和 0.173496，均高于 SimCLR 的 0.074991 和 0.101266。MAE 的类间距离相对增幅更大，因此其类内外距离比更低。该验证集上，MAE 的前 10 维特征能量为 97.91%，SimCLR 为 46.73%。更低的 Uniformity 与更集中的能量谱可同时出现，两项统计分别反映单位向量间距离和中心化特征的方差分布。线性探针上，SimCLR 的验证准确率反而更高。因此，两个全局几何量的排序在这里没有预测线性分类的排序。[CIFAR-100 复核](../audit/cf-stage.md)

在 ImageNet-mini 上，SimCLR 的类内、类间绝对距离都比 MAE 大，类间距离的相对增幅更大，所以比值更低。它的验证 LP 准确率却比 MAE 低 3.01 个百分点。全局距离比概括所有样本对，线性分类还取决于各类沿判别方向的分布。整体更均匀或类内外距离比更低的检查点，在这里没有取得更高的 LP 准确率。

### 表 2　全量验证样本的几何统计

下表使用各包验证集的统计量，H1 使用表上方同输入复核的数值。距离分别按类内 / 类间列出。R 由未舍入余弦距离计算。ImageNet-mini 上的 SimCLR 与其他包的双视图实现不同，Alignment 在包内解释。

| 运行编号 | 平均范数 | 欧氏距离 | 余弦距离 | R | Alignment | Uniformity |
|---|---:|---:|---:|---:|---:|---:|
| [`cf_simclr_raw`](../contributions/07/cf_simclr_raw/stats.csv) | 46.3047 | 17.7189 / 20.6706 | 0.074991 / 0.101266 | 0.740534 | 0.027587 | -0.398185 |
| [`cf_simclr_lp`](../contributions/07/cf_simclr_lp/stats.csv) | 46.3047 | 17.7189 / 20.6706 | 0.074991 / 0.101266 | 0.740534 | 0.027587 | -0.398185 |
| [`cf_simclr_r8`](../contributions/07/cf_simclr_r8/stats.csv) | 38.4928 | 34.4985 / 43.0791 | 0.408257 / 0.628905 | 0.649156 | 0.188057 | -2.446072 |
| [`cf_simclr_r16`](../contributions/07/cf_simclr_r16/stats.csv) | 37.9129 | 34.2731 / 43.7291 | 0.416689 / 0.667632 | 0.624130 | 0.201180 | -2.595111 |
| [`cf_mae_raw`](../contributions/02/cf_mae_raw/stats.csv) | 16.2547 | 7.6510 / 9.1772 | 0.124300 / 0.173496 | 0.716440 | 0.005394 | -0.551011 |
| [`cf_mae_lp`](../contributions/02/cf_mae_lp/stats.csv) | 16.2547 | 7.6510 / 9.1772 | 0.124300 / 0.173496 | 0.716440 | 0.005394 | -0.551011 |
| [`cf_mae_r8`](../contributions/02/cf_mae_r8/stats.csv) | 26.5578 | 24.7964 / 33.8586 | 0.462172 / 0.810177 | 0.570458 | 0.209638 | -2.670439 |
| [`cf_mae_r16`](../contributions/02/cf_mae_r16/stats.csv) | 26.4009 | 24.1407 / 33.8205 | 0.442713 / 0.819301 | 0.540355 | 0.206210 | -2.728289 |
| [`im_simclr_raw`](../contributions/04/im_simclr_raw/stats.csv) | 47.3479 | 22.5215 / 27.2878 | 0.115555 / 0.168017 | 0.687761 | 0.011543 | -0.660903 |
| [`im_simclr_lp`](../contributions/04/im_simclr_lp/stats.csv) | 47.3479 | 22.5215 / 27.2878 | 0.115555 / 0.168017 | 0.687761 | 0.011543 | -0.660903 |
| [`im_simclr_r8`](../contributions/04/im_simclr_r8/stats.csv) | 37.5979 | 38.2589 / 44.5201 | 0.523873 / 0.702387 | 0.745848 | 0.248167 | -2.776137 |
| [`im_simclr_r16`](../contributions/04/im_simclr_r16/stats.csv) | 36.6735 | 37.9040 / 44.3183 | 0.540709 / 0.731575 | 0.739103 | 0.273269 | -2.889160 |
| [`im_mae_raw`](../contributions/06/im_mae_raw/stats.csv) | 16.9099 | 6.3520 / 7.2773 | 0.082316 / 0.105559 | 0.779806 | 0.004352 | -0.357739 |
| [`im_mae_lp`](../contributions/06/im_mae_lp/stats.csv) | 16.9099 | 6.3520 / 7.2773 | 0.082316 / 0.105559 | 0.779806 | 0.004352 | -0.357739 |
| [`im_mae_r8`](../contributions/06/im_mae_r8/stats.csv) | 23.0433 | 23.1493 / 29.2992 | 0.518242 / 0.805526 | 0.643359 | 0.264108 | -2.990362 |
| [`im_mae_r16`](../contributions/06/im_mae_r16/stats.csv) | 23.6887 | 23.7716 / 30.4554 | 0.519472 / 0.824635 | 0.629942 | 0.287522 | -3.039134 |
| [`cf_random`](../contributions/10/cf_random/stats.csv) | 31.6306 | 40.8646 / 43.7907 | 0.841016 / 0.960950 | 0.875193 | 0.566798 | -3.749081 |
| [`im_random`](../contributions/10/im_random/stats.csv) | 42.8677 | 58.2494 / 59.5066 | 0.925083 / 0.964423 | 0.959209 | 0.734042 | -3.826285 |

![CIFAR-100 的类内与类间距离](../contributions/01/cf/stats.png)

![ImageNet-mini 八组的类内、类间余弦和欧氏距离](../contributions/01/im04/stats.png)

**图 2　全量验证集的距离。** CIFAR-100 包含 177,000 对同类和 17,820,000 对异类样本。以 MAE 为例，LP 到 R16 的对齐损失从 0.0054 升至 0.2062，整图距离比从 0.7164 降到 0.5404。两种增强视图的平均差距增大，同类图像之间的平均距离相对于异类图像之间的平均距离却缩小了。

ImageNet-mini 上，各统计覆盖 45,000 对同类和 49,950,000 对异类无序样本。两套 LoRA 配置下，类内和类间距离都增大，Uniformity 更低，Alignment 更高。模型在整图表征上更分散，同一图像两种增强视图的特征也相距更远。这两项统计所用的配对不同 [7]。

MAE 的类内外余弦距离比由 0.779806 降至 0.643359 和 0.629942，与分类改善方向一致。SimCLR 的比值却由 0.687761 升至 0.745848 和 0.739103。[SimCLR 的近邻统计](../contributions/04/interpretation/README.md)给出了另一条线索。按余弦相似度寻找最近的一张其他验证图像，同类命中率从 15.98% 增至 30.92% 和 32.12%。最近邻的局部聚集与所有同类样本对的平均距离比可以朝不同方向变化。

欧氏距离还受特征长度影响。CIFAR-100 上 SimCLR 的平均范数达到 46.30，MAE 为 16.25。此时 SimCLR 的类内欧氏距离更大，余弦距离却更小。分开报告尺度和方向，能避免把向量更长解释成方向更分散 [10]。

### 二维投影与高维距离

CIFAR-100 固定每类 20 张，共 2,000 张验证图像。每个面板使用同一批 ID，raw 和 LP 在独立提取后得到完全相同的特征。[MAE 的 LP 投影](../contributions/02/cf_mae_lp/) · [SimCLR 的 LP 投影](../contributions/07/cf_simclr_lp/)

| 运行 | t-SNE | UMAP |
|---|---:|---:|
| `cf_simclr_raw` | ![cf_simclr_raw tsne](../contributions/07/cf_simclr_raw/tsne.png) | ![cf_simclr_raw umap](../contributions/07/cf_simclr_raw/umap.png) |
| `cf_simclr_r8` | ![cf_simclr_r8 tsne](../contributions/07/cf_simclr_r8/tsne.png) | ![cf_simclr_r8 umap](../contributions/07/cf_simclr_r8/umap.png) |
| `cf_simclr_r16` | ![cf_simclr_r16 tsne](../contributions/07/cf_simclr_r16/tsne.png) | ![cf_simclr_r16 umap](../contributions/07/cf_simclr_r16/umap.png) |
| `cf_mae_raw` | ![cf_mae_raw tsne](../contributions/02/cf_mae_raw/tsne.png) | ![cf_mae_raw umap](../contributions/02/cf_mae_raw/umap.png) |
| `cf_mae_r8` | ![cf_mae_r8 tsne](../contributions/02/cf_mae_r8/tsne.png) | ![cf_mae_r8 umap](../contributions/02/cf_mae_r8/umap.png) |
| `cf_mae_r16` | ![cf_mae_r16 tsne](../contributions/02/cf_mae_r16/tsne.png) | ![cf_mae_r16 umap](../contributions/02/cf_mae_r16/umap.png) |

**图 3a　CIFAR-100 验证子集。** MAE 原始特征的 UMAP 中，多种颜色沿连续的弯曲带分布。适配后的图中可以看到更多局部点团，团块之间留出间隔，同一团块中仍有颜色混合。比较两个秩时，不能用团块在纸面上的疏密替代全量验证集的距离统计。

| 运行与固定样本 | t-SNE | UMAP |
|---|---|---|
| `im_simclr_raw`、`im_simclr_lp`、`im_simclr_r8`、`im_simclr_r16` · 同一批 200 张 | ![SimCLR 的四组 t-SNE](../contributions/04/interpretation/tsne.png) | ![SimCLR 的四组 UMAP](../contributions/04/interpretation/umap.png) |
| `im_mae_raw`、`im_mae_lp` · 同一批 2,000 张 | ![MAE 原始特征的 t-SNE](../contributions/06/im_mae_raw/tsne.png) | ![MAE 原始特征的 UMAP](../contributions/06/im_mae_raw/umap.png) |
| `im_mae_r8` · 同上 | ![MAE R8 的 t-SNE](../contributions/06/im_mae_r8/tsne.png) | ![MAE R8 的 UMAP](../contributions/06/im_mae_r8/umap.png) |
| `im_mae_r16` · 同上 | ![MAE R16 的 t-SNE](../contributions/06/im_mae_r16/tsne.png) | ![MAE R16 的 UMAP](../contributions/06/im_mae_r16/umap.png) |

**图 3b　ImageNet-mini 验证子集。** 种子为 42。SimCLR 从 20 个均匀间隔的数字类别各取 10 张，同类用相同颜色与符号标记。MAE 从 1,000 类各取 2 张，用固定类别颜色标记。两组都合并展示相同的 raw 和 LP 投影。[MAE 的 LP 原图](../contributions/06/im_mae_lp/tsne.png)及 [UMAP 原图](../contributions/06/im_mae_lp/umap.png)可单独查阅。

SimCLR 的两组 LoRA 投影中可见若干同类点聚得更紧，与近邻统计一致。MAE 的 raw 投影呈带状分支，R16 的点云更连续，内部空隙减少。每类仅两个点且不同类别的颜色可能相近，无法从该图判断千类是否分离。各面板独立拟合、抽样范围不同，漂移取自原始 768 维特征。

| 运行 | 时点 | t-SNE | UMAP |
|---|---:|---:|---:|
| `cf_random` | 初始化 | ![cf_random 初始化 tsne](../contributions/10/cf_random/initial/tsne.png) | ![cf_random 初始化 umap](../contributions/10/cf_random/initial/umap.png) |
| `cf_random` | 末轮 | ![cf_random 末轮 tsne](../contributions/10/cf_random/tsne.png) | ![cf_random 末轮 umap](../contributions/10/cf_random/umap.png) |
| `im_random` | 初始化 | ![im_random 初始化 tsne](../contributions/10/im_random/initial/tsne.png) | ![im_random 初始化 umap](../contributions/10/im_random/initial/umap.png) |
| `im_random` | 末轮 | ![im_random 末轮 tsne](../contributions/10/im_random/tsne.png) | ![im_random 末轮 umap](../contributions/10/im_random/umap.png) |

**图 3c　从头训练前后的验证图。** 每个数据集两次绘图使用相同的 2,000 张图像，分别拟合降维模型。尚未训练时，CIFAR-100 与 ImageNet-mini 分别只需 9 和 10 个主方向就能解释九成方差，末轮则分别需要 138 和 341 个。ImageNet-mini 的点云在二维图中从分支状变得更连贯，原空间的均匀性从 −1.6555 降至 −3.8263。尽管分布更均匀，类内外余弦距离比却从 0.8908 升至 0.9592。

## 微调后的表征保留与扰动

### 表 3　相对于同源 raw 的变化

D 按同一图像的余弦相似度求平均后取 1 减该均值。ΔN 为适配后与原始平均范数之比减 1。每行都是对同一检查点 raw 的独立比较，R16 没有从 R8 接续训练。

| 运行编号 | 配对余弦 | D | ΔN | 前十维重叠度 |
|---|---:|---:|---:|---:|
| `cf_simclr_lp` | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| `cf_simclr_r8` | 0.563003 | 0.436997 | -0.168706 | 0.274760 |
| `cf_simclr_r16` | 0.510300 | 0.489700 | -0.181230 | 0.238818 |
| `cf_mae_lp` | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| `cf_mae_r8` | 0.472845 | 0.527155 | +0.633856 | 0.379328 |
| `cf_mae_r16` | 0.464323 | 0.535677 | +0.624201 | 0.383758 |
| `im_simclr_lp` | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| `im_simclr_r8` | 0.582724 | 0.417276 | -0.205922 | 0.327678 |
| `im_simclr_r16` | 0.568008 | 0.431992 | -0.225447 | 0.285576 |
| `im_mae_lp` | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| `im_mae_r8` | 0.371233 | 0.628767 | +0.362710 | 0.413255 |
| `im_mae_r16` | 0.342947 | 0.657053 | +0.400877 | 0.420427 |

四组 LP 都在末轮独立重提验证特征。四组的平均方向漂移与平均范数相对误差均为零，支持 H2。LoRA 的八个对照中，D 均超过 LP，支持 H3。两个数据集上，SimCLR 适配后的平均范数均低于本包 raw，MAE 则都更高。四包中两种秩与原始表征的前十维重叠度均低于 0.43。分类改善可以同时伴随不同方向的尺度变化。

ImageNet-mini 上，LoRA 后，两个检查点的漂移均超过 LP，前十维重叠度均低于 0.43。两者的平均范数却向相反方向变化，SimCLR 降低约两成，MAE 上升约四成。这表明准确率改善并不要求特征范数向同一方向改变。[SimCLR 包内复核](../audit/im04-stage.md) · [MAE 包内复核](../contributions/06/README.md#01-的假设复核)

### 表 4　特征谱和线性分类头谱

前 10、50 维能量为相应奇异值平方和占比。k₉₀ 为累计达到 90% 的最小维数。特征按列中心化，分类头使用未经中心化的权重矩阵。每组 raw 与 LP 的全部特征奇异值一致，表中合列，LP 分类头单列。

| 实验包与矩阵 | E(10) | E(50) | k₉₀ | 数值 |
|---|---:|---:|---:|---:|
| `cf_simclr` raw / LP | 46.73% | 73.77% | 161 | [完整谱](../contributions/07/cf_simclr_raw/spectrum.csv) |
| `cf_simclr` LP 头 | 29.83% | 78.10% | 70 | [完整谱](../contributions/07/cf_simclr_lp/head_spectrum.csv) |
| `cf_simclr` R8 | 29.47% | 60.06% | 255 | [完整谱](../contributions/07/cf_simclr_r8/spectrum.csv) |
| `cf_simclr` R16 | 29.63% | 61.57% | 244 | [完整谱](../contributions/07/cf_simclr_r16/spectrum.csv) |
| `cf_mae` raw / LP | 97.91% | 99.26% | 2 | [完整谱](../contributions/02/cf_mae_raw/spectrum.csv) |
| `cf_mae` LP 头 | 47.85% | 89.85% | 51 | [完整谱](../contributions/02/cf_mae_lp/head_spectrum.csv) |
| `cf_mae` R8 | 68.73% | 83.99% | 103 | [完整谱](../contributions/02/cf_mae_r8/spectrum.csv) |
| `cf_mae` R16 | 67.91% | 84.10% | 102 | [完整谱](../contributions/02/cf_mae_r16/spectrum.csv) |
| `im_simclr` raw / LP | 37.74% | 66.67% | 193 | [完整谱](../contributions/04/im_simclr_raw/spectrum.csv) |
| `im_simclr` LP 头 | 13.27% | 38.44% | 301 | [完整谱](../contributions/04/im_simclr_lp/head_spectrum.csv) |
| `im_simclr` R8 | 17.38% | 45.49% | 343 | [完整谱](../contributions/04/im_simclr_r8/spectrum.csv) |
| `im_simclr` R16 | 17.70% | 46.37% | 334 | [完整谱](../contributions/04/im_simclr_r16/spectrum.csv) |
| `im_mae` raw / LP | 94.58% | 97.83% | 3 | [完整谱](../contributions/06/im_mae_raw/spectrum.csv) |
| `im_mae` LP 头 | 25.48% | 61.37% | 179 | [完整谱](../contributions/06/im_mae_lp/head_spectrum.csv) |
| `im_mae` R8 | 45.58% | 67.96% | 211 | [完整谱](../contributions/06/im_mae_r8/spectrum.csv) |
| `im_mae` R16 | 47.79% | 69.37% | 203 | [完整谱](../contributions/06/im_mae_r16/spectrum.csv) |
| `cf_random` 末轮 | 22.52% | 59.85% | 138 | [完整谱](../contributions/10/cf_random/spectrum.csv) |
| `im_random` 末轮 | 10.28% | 32.67% | 341 | [完整谱](../contributions/10/im_random/spectrum.csv) |

![CIFAR-100 骨干和分类头的谱](../contributions/01/cf/spectrum.png)

![上排为累计能量，下排为完整奇异值谱，左为 SimCLR、右为 MAE](../contributions/01/im04/spectrum.png)

**图 4　上排为累计能量，下排为奇异值。** CIFAR-100 的 LP 分类头有 100 个奇异值，ImageNet-mini 的有 768 个。分类头曲线画至各自谱末端。累计占比逐阶非减，末项为 1。截断处第 10 与第 11 个奇异值均通过非并列检查。

两个数据集上，MAE 原始特征的前十维能量都超过 94%，SimCLR 均低于 47%。在 ImageNet-mini 上，MAE 原始特征用三个方向即可解释九成方差，线性分类头要达到相同权重能量占比则需要 179 个方向。特征方差和分类权重分布描述两个矩阵，仅凭奇异值无法判断二者的方向重合程度 [9]。

在 ImageNet-mini 上，LoRA 让两个检查点的方差分散到更多方向。以 MAE 的 R8 为例，前十个奇异值的平方和从约 31.7 万增至 201.0 万，总平方和则从约 33.5 万增至 440.9 万。前十维占比下降的同时，其绝对能量仍可增加。[MAE 的谱与子空间复核](../contributions/06/review-01/README.md)

CIFAR-100 的 MAE 原始特征只需 2 个方向即可覆盖九成方差，线性头则需 51 个方向覆盖九成权重能量。R8、R16 的特征分别需要 103、102 个方向。SimCLR 的对应维数由 161 增到 255 和 244。两种适配的能量都比原始特征分散，在这两组中升秩后的九成能量维数却略有下降。

### 保留大部分方差，能保住分类成绩吗

沿用阶段稿中提出的主方向对照，先固定两个 CIFAR-100 线性头。主方向仅用各自的 48,000 张训练图像估计，验证时保留训练均值。每个分类头分别接收完整特征、只保留前十维的特征或移除前十维的特征。该分析为事后补充，不读测试预测，不改变运行清单与 H1–H4 判据。

![CIFAR-100 的主方向与线性头](../contributions/01/cf/probe/stats.png)

**图 4 补充　训练集方差与固定线性头的验证准确率。** 右图随机移除十维一栏给出 64 个随机子空间的中位数与全距。MAE 的前十维解释 97.85% 的训练特征方差，却仅解释 53.29% 的类别分数差异方差。只保留前十维时，验证 Top-1 从 59.00% 降至 11.52%。移除前十维时仍有 45.48%。SimCLR 的相应数值为 68.68%、11.73% 和 56.65%。两个头都依赖主方向之外的信号。这里改变了输入分布，不能据此推断重新训练分类头的性能上限。[方法与计数](../audit/probe-axes.md)

为区分输入分布变化与可读出信号的损失，对三种训练特征分别重新拟合线性头。三组的初始化、训练顺序、优化器与预算相同。验证结果按原配置取第 30 轮。

| 骨干 | 完整输入 | 仅留前十 | 去掉前十 |
|---|---:|---:|---:|
| SimCLR | 68.68% | 22.75% | 67.53% |
| MAE | 59.00% | 18.18% | 55.83% |

MAE 去掉前十个方向后，原线性头少答对 811 张。重新拟合时，850 张由错转对，229 张由对转错，净恢复 621 张。剩余 758 维仅占训练方差的 2.15%，在本次训练下仍可正确区分 3,350 张验证图像。与完整特征重新拟合相比，净差 190 张。SimCLR 去掉前十维再拟合后，净少答对 69 张，相差 1.15 个百分点。只保留前十维再拟合时，两模型都比沿用原分类头准确，但仍远低于各自的完整输入。线性头能否在新的输入上调整，直接关系到对移除实验的解释。[重拟合结果](../audit/probe-refit.json)

### 区分共同类别和逐图对应

在同样的 6,000 张 CIFAR-100 验证图上，SimCLR 与 MAE 的 R16 分别答对 4,885 和 4,909 张。净差只有 24 张。分开统计却有 506 张只有 SimCLR 答对，另有 530 张只有 MAE 答对。两者在 17.27% 的图像上正误不同。共同答错的 585 张图里，还有 311 张选了不同的类别。

![同一批验证图上的逐图正误与表征相似性](../contributions/01/cf/cka/stats.png)

**图 5　同一种适配方式下两个检查点的逐图比较。** 左图按分类正误分组。右图实心点为两组整图 CLS 特征分别中心化后的线性 CKA [15]。空心点是在每类内部独立均匀打乱 MAE 图像次序后的精确期望。

| 方法 | 逐图 CKA | 类内置换期望 | 残差 CKA | 残差置换期望 |
|---|---:|---:|---:|---:|
| LP | 0.1298 | 0.0467 | 0.1088 | 0.0016 |
| R8 | 0.2770 | 0.1750 | 0.1352 | 0.0059 |
| R16 | 0.2895 | 0.1913 | 0.1293 | 0.0063 |

保留类别并随机化类内对应，CKA 的期望仍从 LP 的 0.0467 升至 R16 的 0.1913。三个观测值又均高于各自的置换期望。若分别减去所属类别的均值，残差 CKA 从 R8 到 R16 略有下降，和整体现象方向相反。总体相似性提高并不保证同类图像之间的相对关系也更接近。这项事后对照只用验证数据，无显著性推断。[计算方法与计数](../audit/cka.md)

## 秩、跨数据集一致性与假设对照

### 表 5　秩从 8 提到 16 的变化

差值均按 R16 减 R8 计算，分类差值单位为百分点。漂移和子空间的参照均为各自 raw。

| 实验包 | D(R8) | D(R16) | 漂移差 | 重叠度差 | 验证 Top-1 差 | 测试 Top-1 差 | H4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cf_simclr` | 0.436997 | 0.489700 | +0.052704 | -0.035943 | +2.23 | +0.93 | 支持 |
| `cf_mae` | 0.527155 | 0.535677 | +0.008522 | +0.004429 | +1.57 | +1.80 | 支持 |
| `im_simclr` | 0.417276 | 0.431992 | +0.014716 | -0.042102 | -0.21 | +0.18 | 支持 |
| `im_mae` | 0.628767 | 0.657053 | +0.028286 | +0.007172 | +0.90 | +1.60 | 支持 |

CIFAR-100 上，SimCLR 与 MAE 的 R16 相对 R8 漂移差分别为 +0.052704 和 +0.008522。对应的验证 Top-1 变化为 +2.23 和 +1.57 个百分点。在两项 CIFAR-100 实验里，升秩时 SimCLR 与原始特征的主子空间重叠度下降，MAE 却上升。

在 ImageNet-mini 上，SimCLR 的 R16 相对 R8 的漂移差为 +0.014716，支持该运行中的 H4。R16 的验证 Top-1 低 0.21 个百分点，测试 Top-1 高 0.18 个百分点。两者在 1,608 张测试图像上的预测正误不同，净差为 18 张。本次仅使用一个种子、两个秩，升秩对分类的稳定收益仍待检验。[包内校验](../audit/im04-stage.md) · [SimCLR 测试集配对分析](../contributions/04/interpretation/README.md)

MAE 的 R16 逐样本漂移更大，前十维子空间的重叠度也略高。前者衡量每张图像的方向变化，后者衡量整批特征的主方向保留程度。两项统计可以同时升高。[MAE 补充解读](../contributions/06/review-01/README.md)

### 末轮的排序能否概括训练过程

沿用 [MAE 的逐轮分析](../contributions/06/review06.md)，对齐同一训练轮次，比较 R16 减 R8 的验证准确率。下表的差值单位为百分点。最后五轮是事后观察窗口，训练过程反复使用同一批验证样本，各轮不能视为独立重复。

| 实验包 | R8 领先轮数 | 持平 | R16 领先轮数 | 最后五轮平均差 | 末轮差 |
|---|---:|---:|---:|---:|---:|
| `cf_simclr` | 2 | 0 | 18 | +0.853 | +2.23 |
| `cf_mae` | 6 | 0 | 14 | +0.403 | +1.57 |
| `im_simclr` | 4 | 0 | 16 | -0.516 | -0.21 |
| `im_mae` | 10 | 0 | 10 | -0.262 | +0.90 |

![MAE 的 20 轮验证差值和末轮类别距离](../contributions/06/curve.png)

**图 6　ImageNet-mini 上 MAE 的独立复核。** 20 轮中两个秩各领先 10 轮。第 17 轮 R16 比 R8 少答对 119 张，第 20 轮多答对 90 张。最后五轮平均差与预设的末轮结果异号。SimCLR 的 R16 在 16 轮中领先，末轮却低 0.21 个百分点。CIFAR-100 的 R16 分别在 18 和 14 轮中领先。末五轮平均优势是 0.853 和 0.403 个百分点，均小于各自的末轮优势。

### 两个秩的测试集正误变化

在同一测试集上，对齐图像后统计两个末轮模型各自是否答对。“仅 R16 对”减“仅 R8 对”得到净增的正确张数。最后一列按每类答对张数比较。

| 实验包 | 都对 | 仅 R8 对 | 仅 R16 对 | 都错 | 净增 | 占优类别数 R8 / 平 / R16 |
|---|---:|---:|---:|---:|---:|---:|
| `cf_simclr` | 4446 | 327 | 383 | 844 | +56 | 40 / 12 / 48 |
| `cf_mae` | 4461 | 327 | 435 | 777 | +108 | 34 / 10 / 56 |
| `im_simclr` | 4604 | 795 | 813 | 3788 | +18 | 337 / 327 / 336 |
| `im_mae` | 4987 | 815 | 975 | 3223 | +160 | 297 / 328 / 375 |

ImageNet-mini 的 MAE 有 1,790 张图的正误发生变化，R16 净增 160 张。CIFAR-100 上的 MAE 有 762 张正误改变，净增 108 张。若只报告净变化，两个方向上的错误会互相抵消。ImageNet-mini 上 SimCLR 的[配对统计](../contributions/04/interpretation/README.md)随原实验提供，另三组根据封存的末轮预测[复算](../audit/rank_outcomes.py)。公开的[计数表](../audit/test-pairs.csv)可与两秩测试 Top-1 交叉核对，不能由两个准确率单独还原。

![CIFAR-100 上 SimCLR 升秩前后的验证差和测试图像正误](../contributions/07/stats.png)

**图 7　同一张图的两个增强视图更接近，分类就更准吗？** 从 R8 升至 R16，平均视图余弦从 0.90597 降到 0.89941。验证集却多答对 134 张，测试集 710 张改变正误，净增 56 张。类内与类间余弦距离都增大，类间相对增幅更大，故比值下降。双视图对齐、整图分布和读出性能应分开比较。[复核与合成测试](../contributions/07/review07.md)

### 表 6　按训练前判据检验假设

[训练前 v1.0](../hypotheses.md)的方向比较均用未舍入数值。H2 同时检验方向与范数。H3 在相同配置的 H2 有效后分别检验两个秩。每项容差为 10⁻⁶，用于界定数值误差。完整依据见 [小组校验文档](../audit/validation.md)。

| 假设 | 数据与比较 | 判据所用结果 | 本次判定 |
|---|---|---|---|
| H1a | `cf` 和 `im` 各自两组 raw，MAE 减 SimCLR | Uniformity 差为 −0.152826、+0.303164 | cf 反驳，im 支持 |
| H1b | 同上 | 类内外余弦距离比差为 −0.024095、+0.092045 | cf 反驳，im 支持 |
| H2 | 两个数据集的四组 LP 各与同源 raw 比较 | 四组 D 与 ΔN 均为零 | 四组支持 |
| H3 | `cf_simclr` 的 R8、R16 分别减 LP | 漂移差 +0.436997、+0.489700 | 两秩各自支持 |
| H3 | `cf_mae` 的 R8、R16 分别减 LP | 漂移差 +0.527155、+0.535677 | 两秩各自支持 |
| H3 | `im_simclr` 的 R8、R16 分别减 LP | 漂移差 +0.417276、+0.431992 | 两秩各自支持 |
| H3 | `im_mae` 的 R8、R16 分别减 LP | 漂移差 +0.628767、+0.657053 | 两秩各自支持 |
| H4 | `cf_simclr` 的 R16 减 R8 | 漂移差 +0.052704 | 支持 |
| H4 | `cf_mae` 的 R16 减 R8 | 漂移差 +0.008522 | 支持 |
| H4 | `im_simclr` 的 R16 减 R8 | 漂移差 +0.014716 | 支持 |
| H4 | `im_mae` 的 R16 减 R8 | 漂移差 +0.028286 | 支持 |

### 哪些结果可以跨数据集解释

SimCLR 的对比目标施加在投影空间 [1，§4.2]。对齐与均匀性的理论分析以归一化表征和同图增强为基础 [7]。本实验使用整图 CLS，并按类别定义类内外样本对。ImageNet-mini 的两项原始表征指标符合 H1 的预期，CIFAR-100 上方向反转，说明从训练目标推到另一数据集上的类别距离仍需要实测。

Kolesnikov 等观察到，冻结后线性分类的排序会随骨干架构变化 [3，表 1]。本实验固定了架构，两个检查点的排序仍随评估数据集变化。MAE 的线性探针与允许骨干调整后的分类结果可以有很大差距 [2]。这里的低秩适配只放开部分映射，因而两种设置的绝对增益不能直接互换。

两套验证集分别有 100 类、每类 60 张和 1,000 类、每类 10 张。CIFAR-100 原图从 32 × 32 放大至 224 × 224，im04 使用 224 × 224 来源图。分辨率、类别构成及类内采样密度同时变化。我们在同一万张 ImageNet-mini 验证图上做了同图对照。两种输入都走相同的评估流程，其中一路先降至 32 像素再放回 224，冻结编码器。

![两种输入下的均匀性与类内外余弦距离比](../contributions/01/im04/resolution/stats.png)

**图 8　同图分辨率对照。** MAE 减 SimCLR 的均匀性差由 +0.303163 变为 −0.089083，类内外余弦距离比的差由 +0.092045 缩到 +0.000652。只有均匀性重现 CIFAR-100 的排序。缩放同时改变细节和插值痕迹，无法解释全部跨数据集差异。原图对照与原 H1 记录在当前精度下有细微差异，两项指标逐模型相差均小于 10⁻⁶。两种输入都未使用测试集，不改变原有判据。[方法与证据](../audit/resolution.md)

Barlow Twins 约束两个增强视图之间的互相关矩阵 [8]。本组只从一份整图特征矩阵估计方差谱。能量更分散，未必代表双视图交叉相关更接近单位阵。Dong 等的 RLRR 在权重空间考察低秩残差 [6]，而我们还逐图测量了输出方向。权重的低秩结构与表征移动幅度之间需要额外证据。

LoRA 约束参数增量的秩 [4，§4.1]。表 4 显示两个秩的输出方差都分布在远多于 16 个方向上。表 5 中，漂移增大时验证准确率的变化方向也不固定。秩上限、输出分布和分类表现需要分别测量。Kumar 等 [5] 的研究还涉及分布外泛化，本实验的两套数据分别训练和验证，无法据此推断同一个模型跨域后的分类性能。

## 局限与结论

### 局限

- 各组使用种子 42。结果只反映本次运行，秩比较限于 8 和 16。
- 当前 MAE 与 SimCLR 检查点的预训练数据、轮数和训练配方不同，观测差异反映两个具体检查点的整体差别。
- CIFAR-100 采用全量重划，与采用官方划分的文献结果所用样本不同。im04 的抽样来自固定源的前六个分片，前 3 片占 96.068%，可能保留来源顺序带来的抽样偏差。[数据复核](../status/03.md#输入与版本)
- ImageNet-mini 的 SimCLR 分别向 Q、V 注入 LoRA，使用混合精度。其余三组均采用联合 QKV 和 FP32。跨包对照按运行来源和实际配置核实可比范围。[运行来源表](run-sources.md)
- ImageNet-mini 的 SimCLR 独立训练程序仅登记摘要，原脚本由执行者本地保留。仓库可核验本次曲线与统计，但统一工程的联合 QKV 配置无法原样重现该次独立 Q、V 训练。公开谱能检验截断条件，复算子空间重叠度还需要特征或右奇异向量。

- 根据 [MAE 模型卡](https://huggingface.co/timm/vit_base_patch16_224.mae)，该检查点在 ImageNet-1K 上做过自监督预训练。本组 ImageNet-mini 三个子集均从[数据源](https://huggingface.co/datasets/mlnomad/imagenet-1k-224)的训练分片抽取。验证和测试图像没有用于本组下游训练，但无法排除其在无标签预训练阶段出现过。故这里的测试衡量下游留出集表现，不能证明模型对预训练时从未见过的图像有同样优势。

### 结论与后续实验

1. **原始表征。** MAE 的谱在两个数据集上都更集中。Uniformity 与类内外余弦距离比的相对高低随数据集反转，两套数据上这两项数值更低的检查点都有更低的 LP 验证准确率（表 1、2、4）。
2. **线性探针。** 两套数据上的四组 LP 均在容差内保留平均范数和配对方向，分类头可以直接利用冻结表征。MAE 在 ImageNet-mini 的 LP 验证准确率更高，SimCLR 在 CIFAR-100 的 LP 验证准确率更高，冻结骨干的相对优势随任务改变。
3. **LoRA。** 八组低秩适配的末轮验证准确率均高于 LP，方向漂移也均超过 LP。输出发生了改变，但用现有对照仍无法确定哪些主方向直接促成准确率变化。
4. **秩差。** 四个包中，R16 相对 R8 均有更大的方向漂移，末轮验证准确率在三包上升、一包下降。下一步可固定注入方式与精度，采用多个种子核对差异能否复现。

CIFAR-100 上，MAE 冻结时的线性读出落后于 SimCLR，允许低秩适配后却在两个秩上领先。两个数据集上，只训练线性分类头就能超过给定预算下的从头训练。四组预训练对照显示，冻结表征的可读性、适配后的分类表现和几何变化需要分别检验。

## 附录 A　分类与表征指标总表

每行对应一个运行。验证与测试两列为末轮 Top-1。其余均取验证集。R 为类内外余弦距离比，A 为对齐损失，U 为均匀性，D 为方向漂移，O 为前十维主子空间重叠度，E(10) 为前十个方向的能量占比。横线表示不适用。[完整汇总](../audit/observed.csv)

### CIFAR-100

| 运行编号 | 验证 | 测试 | R | A | U | D | O | E(10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cf_simclr_raw` | — | — | 0.741 | 0.028 | -0.398 | — | — | 46.7% |
| `cf_simclr_lp` | 68.68% | 68.90% | 0.741 | 0.028 | -0.398 | 0.000 | 1.000 | 46.7% |
| `cf_simclr_r8` | 79.18% | 79.55% | 0.649 | 0.188 | -2.446 | 0.437 | 0.275 | 29.5% |
| `cf_simclr_r16` | 81.42% | 80.48% | 0.624 | 0.201 | -2.595 | 0.490 | 0.239 | 29.6% |
| `cf_mae_raw` | — | — | 0.716 | 0.005 | -0.551 | — | — | 97.9% |
| `cf_mae_lp` | 59.00% | 58.58% | 0.716 | 0.005 | -0.551 | 0.000 | 1.000 | 97.9% |
| `cf_mae_r8` | 80.25% | 79.80% | 0.570 | 0.210 | -2.670 | 0.527 | 0.379 | 68.7% |
| `cf_mae_r16` | 81.82% | 81.60% | 0.540 | 0.206 | -2.728 | 0.536 | 0.384 | 67.9% |
| `cf_random` | 36.25% | 35.83% | 0.875 | 0.567 | -3.749 | — | — | 22.5% |

### ImageNet-mini

| 运行编号 | 验证 | 测试 | R | A | U | D | O | E(10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `im_simclr_raw` | — | — | 0.688 | 0.012 | -0.661 | — | — | 37.7% |
| `im_simclr_lp` | 45.26% | 45.54% | 0.688 | 0.012 | -0.661 | 0.000 | 1.000 | 37.7% |
| `im_simclr_r8` | 53.97% | 53.99% | 0.746 | 0.248 | -2.776 | 0.417 | 0.328 | 17.4% |
| `im_simclr_r16` | 53.76% | 54.17% | 0.739 | 0.273 | -2.889 | 0.432 | 0.286 | 17.7% |
| `im_mae_raw` | — | — | 0.780 | 0.004 | -0.358 | — | — | 94.6% |
| `im_mae_lp` | 48.27% | 48.47% | 0.780 | 0.004 | -0.358 | 0.000 | 1.000 | 94.6% |
| `im_mae_r8` | 58.30% | 58.02% | 0.643 | 0.264 | -2.990 | 0.629 | 0.413 | 45.6% |
| `im_mae_r16` | 59.20% | 59.62% | 0.630 | 0.288 | -3.039 | 0.657 | 0.420 | 47.8% |
| `im_random` | 5.68% | 5.75% | 0.959 | 0.734 | -3.826 | — | — | 10.3% |

与各自的 LP 相比，八组 LoRA 的验证准确率均有提高。六组中同类图像之间的平均余弦距离相对缩短。另外两组都来自 ImageNet-mini 上的 SimCLR。R 从 0.688 升至 0.746 或 0.739，分类却从 45.26% 提高到 53.97% 或 53.76%。在这些运行中，距离比下降并非准确率提高的必要条件。不同训练方法的设置见[运行来源](run-sources.md)，双视图损失限于包内解读。

<a id="github-teamwork"></a>

## 附录 B　小组如何通过 GitHub 协作

<a href="https://github.com/Truman-min-show/ssl-representation-lab/graphs/contributors"><img width="300" src="../contributions/01/team/contributors/stats.png" alt="GitHub 仓库首页的 Contributors 列表，11 位成员均有成果合入"></a>

全组 11 名成员都通过本人账号提交了成果，并有 PR 合入主分支。组长协调进度与计算资源，组织结果复核。大家在 [Issue 中登记和交接](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)，沿用同一运行编号。文献、代码、图表与报告分别从独立分支发起 PR，使用 GitHub Actions 检查，并用 Codex 辅助巡检和复算。评审同时核对学术内容与原始证据。

![GitHub 协作流程、累计参与人数与每日合入数量](../contributions/01/team/stats.png)

**图 B1　截至全员都有成果合入时的记录。** 统计到北京时间 12 月 30 日 00:24:41 的[仓库版本](https://github.com/Truman-min-show/ssl-representation-lab/tree/b8107839b7cdaebc07719457b10bc135ee81d8fb)，按已合入 PR 的发起账号累计去重。29 个 PR 从发起至合入的中位用时为 17 分 28 秒。18 个在半小时内合入。该用时只反映 PR 处理过程。报告阶段稿提出的两个问题随后由[补充实验](https://github.com/Truman-min-show/ssl-representation-lab/pull/31)跟进，形成同图对照和主方向干预的证据。

一次影响所有组的修订来自 CIFAR-100 的数据核验。最初按标签分层划分时，有 9 组完全相同的像素落在不同集合中。成员提出同标签交换方案，修改数据入口后，另一位成员用原始数据独立重建索引。复核确认 24 条记录改变集合归属，每类样本数保持不变，跨集重复像素组降为零。各实验随后按同一份索引核对输入。[数据划分复核](../status/03.md)

## 引用与复核

文献编号沿用 [文献综述](../review/literature.md)和[原文索引](../review/references.md)。[来源表](run-sources.md)按运行编号去重。[总表](../audit/observed.csv)保留独立结果，原始表征没有分类头，对应单元格为空。两个随机基线仅作对照。

在仓库根目录执行以下命令可从公开汇总和曲线复算主要差值、核对完整谱并重绘图 1、2、4。前八条仅依赖 Python 标准库。重绘使用[项目环境](../docs/run.md)的 Matplotlib。图 3 引用原始投影，重建降维需要原始特征。图 6 由[逐轮复核脚本](../contributions/06/analysis06.py)绘制。

```sh
python audit/verify_validation.py
python audit/compare.py
python audit/test_comparison.py
python audit/verify_im04_spectra.py
python audit/plot_probe.py
python audit/plot_resolution.py
python audit/plot_cka.py
python audit/verify_baselines.py
python audit/plot_im04.py --dataset cf
python audit/plot_im04.py --dataset im
python audit/plot_probe.py --out private/probe.png
python audit/plot_cka.py --out private/cka.png
python audit/plot_resolution.py --out private/resolution.png
```
