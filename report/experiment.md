# 自监督视觉表征在低秩适配中的保留与变化

**GitHub 公开仓库**　<https://github.com/Truman-min-show/ssl-representation-lab>　·　[项目导读](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/guide.pdf)　·　[下载实验报告](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/experiment.pdf)

**项目一第一小组**

## 摘要

本文比较经 SimCLR 和掩码自编码器（MAE）预训练的视觉 Transformer（ViT-B/16）在 CIFAR-100 和 ImageNet-mini 上的表征与分类性能。两种模型的均匀性指标和类内外余弦距离比在两个数据集上的相对高低恰好相反。在各自的数据集上，这两项指标数值较低的模型在线性探针（LP）下的验证准确率也较低。四组实验中，训练线性探针后，骨干网络输出的平均范数和样本特征方向均保持稳定。低秩适配（LoRA）在全部八项比较中均提高了最后一轮的验证准确率，同时引起特征方向漂移。将 LoRA 的秩从 8 提高到 16 后，四组的方向漂移均增大，验证准确率有三组上升、一组下降。相同训练轮数下，从随机初始化开始训练的模型在两个数据集上的验证准确率分别为 36.25% 和 5.68%，均低于相应的线性探针。

## 研究背景与研究问题

SimCLR 通过对比损失使同一图像的两种增强视图在投影空间中相互接近 [1]。MAE 通过重建被遮挡图像块的像素学习视觉表征 [2]。两者的预训练目标不同，但在下游分类任务中都可以用完整图像作为输入，并将分类标记（CLS）对应的特征送入分类头。

线性探针冻结预训练骨干网络，仅训练分类头。LoRA 保留原始骨干权重，在指定投影矩阵上学习低秩增量 [4]。分类准确率相近的模型可能依赖不同的特征。本文结合分类性能、样本方向漂移和主子空间重叠度，检验以下训练前假设。

- **原始表征（H1a、H1b）**　SimCLR 的特征分布更均匀，类内与类间平均余弦距离之比更低。
- **线性探针（H2）**　冻结编码器后，平均方向漂移和平均范数相对误差均在预设容差内。
- **低秩适配（H3）**　LoRA 引起的方向漂移大于线性探针。
- **适配器的秩（H4）**　秩为 16 时的方向漂移大于秩为 8 时的方向漂移。

Munia 等 [11，附录 C 表 2] 在 CIFAR-10 上发现，SimCLR 的分阶段训练与联合训练的准确率排序随标注比例而变。为比较适配方法，本文在每个数据集上固定训练、验证和测试样本，同一模型的各适配方法从相同的预训练权重出发。

## 实验设计与方法

### 实验分组

在每个数据集上分别评估 SimCLR 和 MAE。每种模型均提取未经适配的原始特征，并比较线性探针（LP）、秩为 8 的 LoRA（R8）和秩为 16 的 LoRA（R16）。另在两个数据集上各训练一个随机初始化的监督学习基线，共 18 项实验。假设检验采用最后一轮的验证结果，测试集用于最终分类评估。

### 数据划分与预处理

| 数据集 | 类别数 | 每类训练 / 验证 / 测试图像数 | 训练集 | 验证集 | 测试集 |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 100 | 480 / 60 / 60 | 48,000 | 6,000 | 6,000 |
| ImageNet-mini | 1,000 | 80 / 10 / 10 | 80,000 | 10,000 | 10,000 |

CIFAR-100 合并原始训练集和测试集后按类别重新分层划分。通过 12 次同类别样本交换，将像素完全相同的重复图像归入训练集。ImageNet-mini 从 `mlnomad/imagenet-1k-224` 的前六个训练分片中按类别抽样。

输入图像采用双三次插值缩放到 224 × 224 像素，按 ImageNet 通道均值和标准差归一化。模型在无遮挡的完整图像上提取分类头前的 768 维 CLS 特征。另对每张图像生成两种固定的增强视图，用于测量视图间的特征一致性。

### 预训练模型与训练参数

两种模型均采用 ViT-B/16 架构。MAE 使用 `timm/vit_base_patch16_224.mae` 的编码器。SimCLR 使用 Meta 在 SLIP 项目中发布的纯 SimCLR 模型，该模型在 YFCC15M 上预训练了 25 轮。

各组使用 AdamW 优化器，权重衰减系数为 0.01，有效批量为 128。线性探针使用缓存的训练特征拟合分类头，学习率为 0.001，共 30 轮。LoRA 在全部 12 层自注意力中引入低秩增量，缩放系数 α/r 为 1，适配器和分类头以 0.0005 的学习率联合训练 20 轮。随机初始化的基线以 0.0003 的学习率训练全部参数 30 轮。

CIFAR-100 的两种模型及 ImageNet-mini 的 MAE 对查询（Q）、键（K）和值（V）的联合投影矩阵进行低秩适配，采用单精度浮点数（FP32）训练，每批 8 张，累积 16 批梯度。ImageNet-mini 的 SimCLR 分别更新 Q 和 V，冻结 K，采用半精度（FP16）混合精度训练，每批 64 张，累积 2 批梯度。所有线性探针训练和模型评估均采用 FP32。

联合投影方案中，Q、K、V 共享低秩输入映射。独立投影方案分别学习 Q 和 V 的输入映射。在相同秩下，两种方案的适配器参数量相等，R8 为 294,912，R16 为 589,824。分类头在 CIFAR-100 和 ImageNet-mini 上分别包含 76,900 和 769,000 个参数。

### 假设检验与补充分析

[训练前假设](../hypotheses.md)规定，SimCLR 的均匀性指标（H1a）及类内外余弦距离比（H1b）应低于 MAE。两项比较均使用同一计算环境和相同的验证图像。H2 检验线性探针训练前后的表征稳定性，H3 检验 R8、R16 的方向漂移是否分别大于 LP，H4 检验 R16 的方向漂移是否大于 R8。方向漂移均相对于同一预训练模型的原始特征计算。

主成分投影与分类头重训练、跨模型表征相似性、输入分辨率对照均为事后分析，仅涉及训练集或验证集，独立于上述假设检验。

### 表征评价指标

记图像特征为 $x$，单位向量为 $z=x/\|x\|_2$。按类别分别对同类和异类的无序图像对计算平均距离，排除自身配对。欧氏距离由原始特征计算，余弦距离为 $1-z_i^\top z_j$。类内平均余弦距离除以类间平均余弦距离得到距离比 $R$。对齐损失（Alignment）为同一图像两种增强视图的单位特征间的平均平方欧氏距离。均匀性指标（Uniformity）为 $U=\log\mathbb{E}_{i<j}\exp(-2\|z_i-z_j\|_2^2)$，数值越低，单位球面上的特征分布越分散 [7]。

将适配前后的特征按图像配对，方向漂移 $D$ 为配对特征的平均余弦距离。记 $N$ 为平均特征范数，范数相对变化为 $\Delta N=N_{\text{适配后}}/N_{\text{原始}}-1$。对中心化的特征矩阵作奇异值分解，以前 $k$ 个奇异值平方和占总平方和的比例表示累积能量 $E(k)$。记 $V_0$、$V_1$ 为适配前后前十个右奇异向量组成的列矩阵，主子空间重叠度为 $\|V_0^\top V_1\|_F^2/10$。各矩阵的第 10 和第 11 个奇异值均可区分。

## 分类结果与训练曲线

<p align="center"><strong>表 1　分类性能与验证准确率峰值</strong></p>

Top-1 为预测概率最高的类别与真实类别一致的样本比例。宏 F1 和宏 AUC 分别为各类 F1 分数和一对其余类别的受试者工作特征曲线下面积的平均值。表中除峰值及其首次出现的轮次外，均报告最后一轮的结果。

| 数据集与方法 | 训练 Top-1 | 验证峰值（轮） | 验证 Top-1 | 验证宏 F1 | 验证宏 AUC | 测试 Top-1 | 逐轮记录 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CIFAR-100 SimCLR LP](../contributions/07/cf_simclr_lp/run.json) | 79.80% | 69.45%（26） | 68.68% | 0.685102 | 0.991847 | 68.90% | [曲线](../contributions/07/cf_simclr_lp/curve.csv) |
| [CIFAR-100 SimCLR R8](../contributions/07/cf_simclr_r8/run.json) | 97.69% | 80.98%（7） | 79.18% | 0.792295 | 0.995909 | 79.55% | [曲线](../contributions/07/cf_simclr_r8/curve.csv) |
| [CIFAR-100 SimCLR R16](../contributions/07/cf_simclr_r16/run.json) | 99.95% | 81.53%（18） | 81.42% | 0.813332 | 0.996246 | 80.48% | [曲线](../contributions/07/cf_simclr_r16/curve.csv) |
| [CIFAR-100 MAE LP](../contributions/02/cf_mae_lp/run.json) | 63.55% | 59.10%（28） | 59.00% | 0.585730 | 0.980267 | 58.58% | [曲线](../contributions/02/cf_mae_lp/curve.csv) |
| [CIFAR-100 MAE R8](../contributions/02/cf_mae_r8/run.json) | 99.33% | 81.75%（10） | 80.25% | 0.802466 | 0.995532 | 79.80% | [曲线](../contributions/02/cf_mae_r8/curve.csv) |
| [CIFAR-100 MAE R16](../contributions/02/cf_mae_r16/run.json) | 99.38% | 81.82%（20） | 81.82% | 0.818248 | 0.995843 | 81.60% | [曲线](../contributions/02/cf_mae_r16/curve.csv) |
| [ImageNet-mini SimCLR LP](../contributions/04/im_simclr_lp/run.json) | 85.90% | 45.32%（19） | 45.26% | 0.447021 | 0.990354 | 45.54% | [曲线](../contributions/04/im_simclr_lp/curve.csv) |
| [ImageNet-mini SimCLR R8](../contributions/04/im_simclr_r8/run.json) | 99.99% | 56.42%（6） | 53.97% | 0.536688 | 0.992565 | 53.99% | [曲线](../contributions/04/im_simclr_r8/curve.csv) |
| [ImageNet-mini SimCLR R16](../contributions/04/im_simclr_r16/run.json) | 97.86% | 56.63%（5） | 53.76% | 0.533594 | 0.991971 | 54.17% | [曲线](../contributions/04/im_simclr_r16/curve.csv) |
| [ImageNet-mini MAE LP](../contributions/06/im_mae_lp/run.json) | 62.54% | 48.33%（26） | 48.27% | 0.477703 | 0.987190 | 48.47% | [曲线](../contributions/06/im_mae_lp/curve.csv) |
| [ImageNet-mini MAE R8](../contributions/06/im_mae_r8/run.json) | 99.86% | 60.61%（6） | 58.30% | 0.581244 | 0.990141 | 58.02% | [曲线](../contributions/06/im_mae_r8/curve.csv) |
| [ImageNet-mini MAE R16](../contributions/06/im_mae_r16/run.json) | 99.98% | 60.72%（7） | 59.20% | 0.589675 | 0.989787 | 59.62% | [曲线](../contributions/06/im_mae_r16/curve.csv) |
| [CIFAR-100 随机初始化](../contributions/10/cf_random/run.json) | 97.03% | 36.98%（16） | 36.25% | 0.361046 | 0.915025 | 35.83% | [曲线](../contributions/10/cf_random/curve.csv) |
| [ImageNet-mini 随机初始化](../contributions/10/im_random/run.json) | 99.01% | 7.44%（12） | 5.68% | 0.053028 | 0.802472 | 5.75% | [曲线](../contributions/10/im_random/curve.csv) |

采用线性探针时，SimCLR 在 CIFAR-100 上的验证准确率比 MAE 高 9.68 个百分点。在 ImageNet-mini 上，MAE 则比 SimCLR 高 3.01 个百分点。

在 CIFAR-100 上，SimCLR 的 R8、R16 验证准确率相对 LP 分别提高了 10.50 和 12.73 个百分点，MAE 分别提高了 21.25 和 22.82 个百分点。采用 LoRA 后，MAE 在 R8 和 R16 下的验证准确率均超过 SimCLR。

在 ImageNet-mini 上，R8 和 R16 的验证准确率、宏 F1 和宏 AUC 均高于对应的 LP。SimCLR 在 R8 和 R16 下的验证准确率分别提高了 8.71 和 8.50 个百分点，MAE 分别提高了 10.03 和 10.93 个百分点。对于 MAE，R16 的准确率和宏 F1 高于 R8，宏 AUC 略低。

![CIFAR-100 训练和验证准确率](../contributions/01/journal/fig01/stats.png)

![两种检查点的训练和验证 Top-1 曲线](../contributions/01/journal/fig02/stats.png)

<p align="center"><strong>图 1　CIFAR-100（上图）与 ImageNet-mini（下图）的 Top-1 准确率曲线</strong></p>

在 CIFAR-100 上，SimCLR 和 MAE 的 R8 验证准确率分别在第 7、10 轮达到峰值，R16 则分别在第 18、20 轮达到峰值。根据 [MAE 验证曲线](../contributions/02/curve.png)，R8 的正确分类数从峰值 4,905 张降至末轮 4,815 张。R16 在末轮正确分类 4,909 张。两种秩各自的峰值只差 4 张，末轮却相差 94 张。

在 ImageNet-mini 上，四组 LoRA 的验证准确率均在第 5 至 7 轮达到峰值。最后一轮训练准确率均超过 97%，验证准确率较峰值下降了 1.52 至 2.87 个百分点，提示训练后期出现过拟合。

### 随机初始化与全参数训练

为考察预训练对下游分类的影响，随机初始化的模型与线性探针采用相同的数据划分和训练轮数。随机初始化的模型在第一次参数更新前和第 30 轮结束时各提取一次验证特征。

![随机初始化的两套监督基线](../contributions/01/journal/fig03/stats.png)

<p align="center"><strong>图 1 补充　随机初始化监督学习基线的准确率和特征能量谱</strong></p>

从头训练的模型在两个数据集上的验证和测试准确率均低于相应的线性探针。CIFAR-100 的训练准确率为 97.03%，验证准确率为 36.25%，相差 60.78 个百分点。ImageNet-mini 的验证准确率在第 12 轮达到 7.44%，到第 30 轮降至 5.68%，同期训练准确率达到 99.01%。两组训练均出现明显的过拟合。两套数据的[同种子重复实验](#repetition)也呈现这一趋势。

随机初始化时，两套验证集的前十个主方向均已解释九成以上的特征方差。在 ImageNet-mini 上，从头训练后特征的均匀性指标低于四组 LoRA，验证准确率却仅为 5.68%。这一结果表明，特征在单位球面上分布得更均匀，并不足以保证类别可分。

## 表征几何与分类性能

### 预训练模型的原始特征

两项差值均按 MAE 减 SimCLR 计算，使用未舍入的数值与 10⁻⁶ 的容差比较。

| 验证集 | Uniformity，MAE / SimCLR | 类内外余弦距离比，MAE / SimCLR | H1a 差值与判定 | H1b 差值与判定 |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-100（6,000 张） | −0.551011 / −0.398185 | 0.716440 / 0.740534 | −0.152826 · 反驳 | −0.024095 · 反驳 |
| ImageNet-mini（10,000 张） | −0.357739 / −0.660903 | 0.779806 / 0.687761 | +0.303164 · 支持 | +0.092045 · 支持 |

在 CIFAR-100 上，MAE 的类内和类间余弦距离分别为 0.124300 和 0.173496，均高于 SimCLR 的 0.074991 和 0.101266。由于类间距离的相对增幅更大，MAE 的距离比更低。同时，MAE 的均匀性指标较低，前十个主方向解释的方差却达 97.91%，高于 SimCLR 的 46.73%。前者描述单位向量间的距离分布，后者反映中心化特征的方差在各主方向上的分配。

在 ImageNet-mini 上，SimCLR 的类内、类间余弦距离均大于 MAE，类间距离的相对增幅更大，距离比因而更低。两个数据集上的几何指标排序相反，且每个数据集上距离比较低的模型在线性探针下的验证准确率也较低。

<p align="center"><strong>表 2　全量验证样本的几何统计</strong></p>

欧氏距离与余弦距离均按类内、类间的顺序列出。ImageNet-mini 的 SimCLR 使用不同的增强实现，对齐损失仅在相同数据集和同一预训练模型的各适配方法之间比较。

| 数据集与方法 | 平均范数 | 欧氏距离 | 余弦距离 | R | Alignment | Uniformity |
|---|---:|---:|---:|---:|---:|---:|
| [CIFAR-100 SimCLR 原始特征](../contributions/07/cf_simclr_raw/stats.csv) | 46.3047 | 17.7189 / 20.6706 | 0.074991 / 0.101266 | 0.740534 | 0.027587 | -0.398185 |
| [CIFAR-100 SimCLR LP](../contributions/07/cf_simclr_lp/stats.csv) | 46.3047 | 17.7189 / 20.6706 | 0.074991 / 0.101266 | 0.740534 | 0.027587 | -0.398185 |
| [CIFAR-100 SimCLR R8](../contributions/07/cf_simclr_r8/stats.csv) | 38.4928 | 34.4985 / 43.0791 | 0.408257 / 0.628905 | 0.649156 | 0.188057 | -2.446072 |
| [CIFAR-100 SimCLR R16](../contributions/07/cf_simclr_r16/stats.csv) | 37.9129 | 34.2731 / 43.7291 | 0.416689 / 0.667632 | 0.624130 | 0.201180 | -2.595111 |
| [CIFAR-100 MAE 原始特征](../contributions/02/cf_mae_raw/stats.csv) | 16.2547 | 7.6510 / 9.1772 | 0.124300 / 0.173496 | 0.716440 | 0.005394 | -0.551011 |
| [CIFAR-100 MAE LP](../contributions/02/cf_mae_lp/stats.csv) | 16.2547 | 7.6510 / 9.1772 | 0.124300 / 0.173496 | 0.716440 | 0.005394 | -0.551011 |
| [CIFAR-100 MAE R8](../contributions/02/cf_mae_r8/stats.csv) | 26.5578 | 24.7964 / 33.8586 | 0.462172 / 0.810177 | 0.570458 | 0.209638 | -2.670439 |
| [CIFAR-100 MAE R16](../contributions/02/cf_mae_r16/stats.csv) | 26.4009 | 24.1407 / 33.8205 | 0.442713 / 0.819301 | 0.540355 | 0.206210 | -2.728289 |
| [ImageNet-mini SimCLR 原始特征](../contributions/04/im_simclr_raw/stats.csv) | 47.3479 | 22.5215 / 27.2878 | 0.115555 / 0.168017 | 0.687761 | 0.011543 | -0.660903 |
| [ImageNet-mini SimCLR LP](../contributions/04/im_simclr_lp/stats.csv) | 47.3479 | 22.5215 / 27.2878 | 0.115555 / 0.168017 | 0.687761 | 0.011543 | -0.660903 |
| [ImageNet-mini SimCLR R8](../contributions/04/im_simclr_r8/stats.csv) | 37.5979 | 38.2589 / 44.5201 | 0.523873 / 0.702387 | 0.745848 | 0.248167 | -2.776137 |
| [ImageNet-mini SimCLR R16](../contributions/04/im_simclr_r16/stats.csv) | 36.6735 | 37.9040 / 44.3183 | 0.540709 / 0.731575 | 0.739103 | 0.273269 | -2.889160 |
| [ImageNet-mini MAE 原始特征](../contributions/06/im_mae_raw/stats.csv) | 16.9099 | 6.3520 / 7.2773 | 0.082316 / 0.105559 | 0.779806 | 0.004352 | -0.357739 |
| [ImageNet-mini MAE LP](../contributions/06/im_mae_lp/stats.csv) | 16.9099 | 6.3520 / 7.2773 | 0.082316 / 0.105559 | 0.779806 | 0.004352 | -0.357739 |
| [ImageNet-mini MAE R8](../contributions/06/im_mae_r8/stats.csv) | 23.0433 | 23.1493 / 29.2992 | 0.518242 / 0.805526 | 0.643359 | 0.264108 | -2.990362 |
| [ImageNet-mini MAE R16](../contributions/06/im_mae_r16/stats.csv) | 23.6887 | 23.7716 / 30.4554 | 0.519472 / 0.824635 | 0.629942 | 0.287522 | -3.039134 |
| [CIFAR-100 随机初始化](../contributions/10/cf_random/stats.csv) | 31.6306 | 40.8646 / 43.7907 | 0.841016 / 0.960950 | 0.875193 | 0.566798 | -3.749081 |
| [ImageNet-mini 随机初始化](../contributions/10/im_random/stats.csv) | 42.8677 | 58.2494 / 59.5066 | 0.925083 / 0.964423 | 0.959209 | 0.734042 | -3.826285 |

![CIFAR-100 的类内与类间距离](../contributions/01/journal/fig05/stats.png)

![ImageNet-mini 八组的类内、类间余弦和欧氏距离](../contributions/01/journal/fig06/stats.png)

<p align="center"><strong>图 2　完整验证集上的类内与类间距离</strong></p>

在 CIFAR-100 上，从 LP 到 R16，MAE 的对齐损失从 0.0054 升至 0.2062，距离比从 0.7164 降至 0.5404。前者表明同一图像的两个增强视图相距更远，后者反映类间距离的相对增幅超过了类内距离。

在 ImageNet-mini 上，相比各自的 LP，两种模型经 LoRA 适配后的类内和类间距离均增大，均匀性指标下降，对齐损失升高。不同图像的特征更加分散，同一图像两种增强视图的特征距离也增大了。

MAE 的距离比由 0.779806 降至 R8 的 0.643359 和 R16 的 0.629942。SimCLR 的距离比却由 0.687761 升至 0.745848 和 0.739103。按余弦相似度检索每张验证图像的最近邻并排除其自身后，SimCLR 的同类命中率从 15.98% 提高到 30.92% 和 32.12%。尽管全局距离比升高，局部邻域中的类别一致性仍有改善。

特征长度也影响欧氏距离 [10]。例如，CIFAR-100 上 SimCLR 与 MAE 的原始特征平均范数分别为 46.30 和 16.25。SimCLR 的类内欧氏距离更大，类内余弦距离却更小。

### 特征空间的二维投影

采用 t-SNE 和 UMAP 展示固定验证子集的局部结构，随机种子为 42。各面板独立拟合，坐标无法直接比较。距离和漂移均由完整验证集的 768 维特征计算。CIFAR-100 从每类抽取 20 张，共 2,000 张，各方法使用相同样本。LP 与原始特征一致，图中合并展示。

| 模型与方法 | t-SNE | UMAP |
|---|---:|---:|
| SimCLR 原始特征 | ![cf_simclr_raw tsne](../contributions/07/cf_simclr_raw/tsne.png) | ![cf_simclr_raw umap](../contributions/07/cf_simclr_raw/umap.png) |
| SimCLR R8 | ![cf_simclr_r8 tsne](../contributions/07/cf_simclr_r8/tsne.png) | ![cf_simclr_r8 umap](../contributions/07/cf_simclr_r8/umap.png) |
| SimCLR R16 | ![cf_simclr_r16 tsne](../contributions/07/cf_simclr_r16/tsne.png) | ![cf_simclr_r16 umap](../contributions/07/cf_simclr_r16/umap.png) |
| MAE 原始特征 | ![cf_mae_raw tsne](../contributions/02/cf_mae_raw/tsne.png) | ![cf_mae_raw umap](../contributions/02/cf_mae_raw/umap.png) |
| MAE R8 | ![cf_mae_r8 tsne](../contributions/02/cf_mae_r8/tsne.png) | ![cf_mae_r8 umap](../contributions/02/cf_mae_r8/umap.png) |
| MAE R16 | ![cf_mae_r16 tsne](../contributions/02/cf_mae_r16/tsne.png) | ![cf_mae_r16 umap](../contributions/02/cf_mae_r16/umap.png) |

<p align="center"><strong>图 3a　CIFAR-100 验证子集的二维投影</strong></p>

MAE 原始特征的 UMAP 投影中，多种颜色沿连续的弯曲带分布。适配后形成更多相互分隔的局部簇，部分簇内仍包含多个类别。

| 模型与绘图样本 | t-SNE | UMAP |
|---|---|---|
| SimCLR 原始特征、LP、R8、R16（20 类，每类 10 张） | ![SimCLR 的四组 t-SNE](../contributions/04/interpretation/tsne.png) | ![SimCLR 的四组 UMAP](../contributions/04/interpretation/umap.png) |
| MAE 原始特征与 LP（1,000 类，每类 2 张） | ![MAE 原始特征的 t-SNE](../contributions/06/im_mae_raw/tsne.png) | ![MAE 原始特征的 UMAP](../contributions/06/im_mae_raw/umap.png) |
| MAE R8 · 同上 | ![MAE R8 的 t-SNE](../contributions/06/im_mae_r8/tsne.png) | ![MAE R8 的 UMAP](../contributions/06/im_mae_r8/umap.png) |
| MAE R16 · 同上 | ![MAE R16 的 t-SNE](../contributions/06/im_mae_r16/tsne.png) | ![MAE R16 的 UMAP](../contributions/06/im_mae_r16/umap.png) |

<p align="center"><strong>图 3b　ImageNet-mini 验证子集的二维投影</strong></p>

SimCLR 按类别编号等间隔选取 20 类，每类 10 张，用颜色和符号区分类别。MAE 从 1,000 类各取 2 张，颜色表示类别。两种抽样规模不同，散点密度不具可比性。

SimCLR 的两种 LoRA 投影中，部分同类样本聚集得更紧密，与最近邻同类命中率提高的结果一致。MAE 原始特征的投影呈带状分支，R16 的点云更连续，内部空隙减少。

| 模型与方法 | 时点 | t-SNE | UMAP |
|---|---:|---:|---:|
| CIFAR-100 | 初始化 | ![cf_random 初始化 tsne](../contributions/10/cf_random/initial/tsne.png) | ![cf_random 初始化 umap](../contributions/10/cf_random/initial/umap.png) |
| CIFAR-100 | 末轮 | ![cf_random 末轮 tsne](../contributions/10/cf_random/tsne.png) | ![cf_random 末轮 umap](../contributions/10/cf_random/umap.png) |
| ImageNet-mini | 初始化 | ![im_random 初始化 tsne](../contributions/10/im_random/initial/tsne.png) | ![im_random 初始化 umap](../contributions/10/im_random/initial/umap.png) |
| ImageNet-mini | 末轮 | ![im_random 末轮 tsne](../contributions/10/im_random/tsne.png) | ![im_random 末轮 umap](../contributions/10/im_random/umap.png) |

<p align="center"><strong>图 3c　随机初始化与监督训练后的特征投影</strong></p>

每个数据集在训练前后使用相同的 2,000 张图像。ImageNet-mini 的投影从分支状变得更连贯，原空间中的均匀性指标从 −1.6555 降至 −3.8263，类内外余弦距离比从 0.8908 升至 0.9592。

## 适配前后的表征变化

<p align="center"><strong>表 3　相对原始特征的方向漂移、范数变化和主子空间重叠度</strong></p>

R8 和 R16 独立训练，均与同一预训练模型在相同验证图像上的原始特征比较。

| 数据集与方法 | 配对余弦 | D | ΔN | 前十维重叠度 |
|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR LP | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| CIFAR-100 SimCLR R8 | 0.563003 | 0.436997 | -0.168706 | 0.274760 |
| CIFAR-100 SimCLR R16 | 0.510300 | 0.489700 | -0.181230 | 0.238818 |
| CIFAR-100 MAE LP | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| CIFAR-100 MAE R8 | 0.472845 | 0.527155 | +0.633856 | 0.379328 |
| CIFAR-100 MAE R16 | 0.464323 | 0.535677 | +0.624201 | 0.383758 |
| ImageNet-mini SimCLR LP | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| ImageNet-mini SimCLR R8 | 0.582724 | 0.417276 | -0.205922 | 0.327678 |
| ImageNet-mini SimCLR R16 | 0.568008 | 0.431992 | -0.225447 | 0.285576 |
| ImageNet-mini MAE LP | 1.000000 | 0.000000 | +0.000000 | 1.000000 |
| ImageNet-mini MAE R8 | 0.371233 | 0.628767 | +0.362710 | 0.413255 |
| ImageNet-mini MAE R16 | 0.342947 | 0.657053 | +0.400877 | 0.420427 |

四组 LP 训练结束后重新提取的验证特征，其平均方向漂移与平均范数相对误差均为零，支持 H2。八组 LoRA 的方向漂移均大于 LP，支持 H3。LoRA 适配后，特征与原始特征的前十维主子空间重叠度均低于 0.43。

在两个数据集上，LoRA 适配后 SimCLR 的平均范数均降低，MAE 的平均范数均升高。例如在 ImageNet-mini 上，前者降低约两成，后者升高约四成。两种模型在范数变化方向相反的情况下均提高了分类准确率。

<p align="center"><strong>表 4　特征谱和线性分类头谱</strong></p>

$k_{90}$ 为累积能量首次达到 90% 所需的维数。特征矩阵按列中心化，线性分类头使用未中心化的权重矩阵。原始特征与 LP 特征的奇异值完全一致，合并列出。

| 数据集、模型与矩阵 | E(10) | E(50) | k₉₀ | 数值 |
|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR 原始特征 / LP | 46.73% | 73.77% | 161 | [完整谱](../contributions/07/cf_simclr_raw/spectrum.csv) |
| CIFAR-100 SimCLR LP 分类头 | 29.83% | 78.10% | 70 | [完整谱](../contributions/07/cf_simclr_lp/head_spectrum.csv) |
| CIFAR-100 SimCLR R8 | 29.47% | 60.06% | 255 | [完整谱](../contributions/07/cf_simclr_r8/spectrum.csv) |
| CIFAR-100 SimCLR R16 | 29.63% | 61.57% | 244 | [完整谱](../contributions/07/cf_simclr_r16/spectrum.csv) |
| CIFAR-100 MAE 原始特征 / LP | 97.91% | 99.26% | 2 | [完整谱](../contributions/02/cf_mae_raw/spectrum.csv) |
| CIFAR-100 MAE LP 分类头 | 47.85% | 89.85% | 51 | [完整谱](../contributions/02/cf_mae_lp/head_spectrum.csv) |
| CIFAR-100 MAE R8 | 68.73% | 83.99% | 103 | [完整谱](../contributions/02/cf_mae_r8/spectrum.csv) |
| CIFAR-100 MAE R16 | 67.91% | 84.10% | 102 | [完整谱](../contributions/02/cf_mae_r16/spectrum.csv) |
| ImageNet-mini SimCLR 原始特征 / LP | 37.74% | 66.67% | 193 | [完整谱](../contributions/04/im_simclr_raw/spectrum.csv) |
| ImageNet-mini SimCLR LP 分类头 | 13.27% | 38.44% | 301 | [完整谱](../contributions/04/im_simclr_lp/head_spectrum.csv) |
| ImageNet-mini SimCLR R8 | 17.38% | 45.49% | 343 | [完整谱](../contributions/04/im_simclr_r8/spectrum.csv) |
| ImageNet-mini SimCLR R16 | 17.70% | 46.37% | 334 | [完整谱](../contributions/04/im_simclr_r16/spectrum.csv) |
| ImageNet-mini MAE 原始特征 / LP | 94.58% | 97.83% | 3 | [完整谱](../contributions/06/im_mae_raw/spectrum.csv) |
| ImageNet-mini MAE LP 分类头 | 25.48% | 61.37% | 179 | [完整谱](../contributions/06/im_mae_lp/head_spectrum.csv) |
| ImageNet-mini MAE R8 | 45.58% | 67.96% | 211 | [完整谱](../contributions/06/im_mae_r8/spectrum.csv) |
| ImageNet-mini MAE R16 | 47.79% | 69.37% | 203 | [完整谱](../contributions/06/im_mae_r16/spectrum.csv) |
| CIFAR-100 随机初始化（末轮） | 22.52% | 59.85% | 138 | [完整谱](../contributions/10/cf_random/spectrum.csv) |
| ImageNet-mini 随机初始化（末轮） | 10.28% | 32.67% | 341 | [完整谱](../contributions/10/im_random/spectrum.csv) |

![CIFAR-100 骨干和分类头的谱](../contributions/01/journal/fig09/stats.png)

![上排为累计能量，下排为完整奇异值谱，左为 SimCLR、右为 MAE](../contributions/01/journal/fig10/stats.png)

<p align="center"><strong>图 4　特征矩阵与线性分类头的能量谱</strong></p>

在两个数据集上，MAE 原始特征的前十个主方向均解释了超过 94% 的方差，SimCLR 则均低于 47%。在 ImageNet-mini 上，MAE 的前三个主方向即可解释九成方差，而分类头需要 179 个方向才能达到九成权重能量。两者的能量集中程度不同，方向是否重合还取决于相应的奇异向量 [9]。

根据 CIFAR-100 上 MAE 的[累计能量曲线](../contributions/02/spectrum.png)，R8 和 R16 分别需要 103 个和 102 个主成分来解释 90% 的方差。将阈值提高到 95% 时，两者均需 204 个主成分。尽管能量分布接近，两者的末轮验证准确率仍相差 1.57 个百分点。[分析脚本](../contributions/02/analysis02.py)可核对曲线与特征谱。

LoRA 适配后，两种模型的特征方差分散到更多方向。以 ImageNet-mini 上的 MAE 为例，从原始特征到 R8，前十个奇异值的平方和从约 31.7 万增至 201.0 万，总平方和则从约 33.5 万增至 440.9 万。总能量增长更快，因此前十维的绝对能量增大，占比却下降。

在 CIFAR-100 上，MAE 的 $k_{90}$ 从 2 增至 R8 的 103 和 R16 的 102，SimCLR 则从 161 增至 255 和 244。两个模型的 R16 均比 R8 需要略少的主方向就能解释九成方差。

### 主成分投影对线性分类的影响

为评估高方差主成分对分类的贡献，分别用 CIFAR-100 的 48,000 张训练图像估计两个模型的主方向。固定已训练的线性分类头，比较完整特征、仅保留前十个主方向和移除前十个主方向三种输入。投影均保留训练特征的均值。

![CIFAR-100 的主方向与线性头](../contributions/01/journal/fig11/stats.png)

<p align="center"><strong>图 4 补充　前十个主成分对特征和类别分数差异的方差解释率与固定分类器的验证准确率</strong></p>

随机对照每次移除一个十维随机子空间，统计 64 次验证准确率的中位数和取值范围。

MAE 的前十个主方向解释了 97.85% 的训练特征方差，却仅解释了类别分数差异方差的 53.29%。仅保留这十个方向时，验证准确率从 59.00% 降至 11.52%。移除这十个方向时，准确率仍有 45.48%。SimCLR 在完整、仅保留和移除前十个主方向时的准确率分别为 68.68%、11.73% 和 56.65%。两个分类头均依赖主方向以外的特征。

投影改变了分类器的输入分布。为检验模型重新训练后能利用多少剩余信息，在三种训练特征上分别重新拟合线性分类头，保持初始化、样本顺序、优化器和训练轮数一致。下表列出第 30 轮的验证准确率。

| 预训练模型 | 完整特征 | 仅保留前十个主方向 | 移除前十个主方向 |
|---|---:|---:|---:|
| SimCLR | 68.68% | 22.75% | 67.53% |
| MAE | 59.00% | 18.18% | 55.83% |

移除 MAE 的前十个主方向后，剩余 758 维仅占训练特征方差的 2.15%。重新训练分类头后，验证准确率由 45.48% 提高到 55.83%，比使用完整特征低 3.17 个百分点。SimCLR 重新训练后的准确率为 67.53%，较完整输入低 1.15 个百分点。相比之下，仅保留前十个主方向时，即使重新训练，两个模型的准确率仍不足 23%。这表明低方差方向保留了可供线性分类器利用的类别信息。

### 跨模型的预测一致性与表征相似性

在 CIFAR-100 的 6,000 张验证图像中，SimCLR 和 MAE 的 R16 模型分别正确分类了 4,885 和 4,909 张，相差 24 张。按图像配对后，506 张仅 SimCLR 分类正确，530 张仅 MAE 分类正确，合计占验证集的 17.27%。在两个模型均误分类的 585 张图像中，311 张的预测类别不同。

![CIFAR-100 验证集的分类结果与表征相似性](../contributions/01/journal/fig12/stats.png)

<p align="center"><strong>图 5　相同适配方法下的跨模型比较</strong></p>

跨模型相似性采用线性中心化核对齐度（CKA）[15]，基准为类内置换的理论期望。

| 方法 | 逐图 CKA | 类内置换期望 | 残差 CKA | 残差置换期望 |
|---|---:|---:|---:|---:|
| LP | 0.1298 | 0.0467 | 0.1088 | 0.0016 |
| R8 | 0.2770 | 0.1750 | 0.1352 | 0.0059 |
| R16 | 0.2895 | 0.1913 | 0.1293 | 0.0063 |

从 LP 到 R16，保留类别对应关系、随机打乱类内样本次序后的 CKA 期望从 0.0467 增至 0.1913。三个实测值均高于各自的置换期望。将每个样本减去所属类别的特征均值后，残差 CKA 从 R8 的 0.1352 降至 R16 的 0.1293，而整体 CKA 略有上升。这表明整体相似性提高的同时，类内样本的相对关系未必更加接近。

## LoRA 秩对表征变化与分类性能的影响

<p align="center"><strong>表 5　秩从 8 提高至 16 后的指标变化</strong></p>

差值均按 R16 减 R8 计算，准确率差的单位为百分点。方向漂移和主子空间重叠度均以适配前的特征为参照。

| 数据集与模型 | D(R8) | D(R16) | 漂移差 | 重叠度差 | 验证 Top-1 差 | 测试 Top-1 差 | H4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | 0.436997 | 0.489700 | +0.052704 | -0.035943 | +2.23 | +0.93 | 支持 |
| CIFAR-100 MAE | 0.527155 | 0.535677 | +0.008522 | +0.004429 | +1.57 | +1.80 | 支持 |
| ImageNet-mini SimCLR | 0.417276 | 0.431992 | +0.014716 | -0.042102 | -0.21 | +0.18 | 支持 |
| ImageNet-mini MAE | 0.628767 | 0.657053 | +0.028286 | +0.007172 | +0.90 | +1.60 | 支持 |

将秩从 8 提高至 16 后，四组实验的方向漂移均增大，支持 H4。CIFAR-100 上 SimCLR 和 MAE 的验证准确率分别提高了 2.23 和 1.57 个百分点。

ImageNet-mini 上的 SimCLR 是唯一一组 R16 验证准确率低于 R8 的实验，两者相差 0.21 个百分点。测试集上的排序相反，R16 高出 0.18 个百分点。两个模型在 1,608 张测试图像上的分类正误不一致，正确分类总数却只相差 18 张。

在两个数据集上，随秩提高，SimCLR 与原始特征的前十维主子空间重叠度下降，MAE 则略有上升。方向漂移衡量单个样本的特征变化，主子空间重叠度衡量整体验证特征中高方差方向的保留程度。因此，样本的平均方向漂移增大时，主子空间仍可能与原始特征更加接近。

### 训练过程中不同秩的验证准确率

逐轮计算 R16 与 R8 的验证准确率之差，单位为百分点。最后五轮的平均值用于事后描述训练后期的波动。各轮共用相同验证样本，不能视为独立重复。

| 数据集与模型 | R8 领先轮数 | 持平 | R16 领先轮数 | 最后五轮平均差 | 末轮差 |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | 2 | 0 | 18 | +0.853 | +2.23 |
| CIFAR-100 MAE | 6 | 0 | 14 | +0.403 | +1.57 |
| ImageNet-mini SimCLR | 4 | 0 | 16 | -0.516 | -0.21 |
| ImageNet-mini MAE | 10 | 0 | 10 | -0.262 | +0.90 |

![MAE 的 20 轮验证差值及类内外余弦和欧氏距离比](../contributions/01/journal/fig13/stats.png)

<p align="center"><strong>图 6　ImageNet-mini 上 MAE 的逐轮验证准确率差和类内与类间平均距离之比</strong></p>

R8 和 R16 各有 10 轮准确率较高。第 17 轮，R16 正确分类的样本比 R8 少 119 张，第 20 轮则多 90 张。最后五轮的平均差为 −0.262 个百分点，与末轮差值的符号相反。SimCLR 的 R16 在 16 轮中准确率较高，末轮则较低。相比之下，CIFAR-100 上两个模型的 R16 在最后五轮平均值和末轮准确率上均高于 R8。

### 测试集的样本级分类差异

按图像配对统计 R8 和 R16 末轮模型的分类结果。净增量为 R16 相对 R8 正确分类样本数的变化。最后一列按每类正确分类样本数比较 R8 与 R16。

| 数据集与模型 | 均正确 | 仅 R8 正确 | 仅 R16 正确 | 均误分类 | 净增量 | 类别数（R8 较高 / 持平 / R16 较高） |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | 4446 | 327 | 383 | 844 | +56 | 40 / 12 / 48 |
| CIFAR-100 MAE | 4461 | 327 | 435 | 777 | +108 | 34 / 10 / 56 |
| ImageNet-mini SimCLR | 4604 | 795 | 813 | 3788 | +18 | 337 / 327 / 336 |
| ImageNet-mini MAE | 4987 | 815 | 975 | 3223 | +160 | 297 / 328 / 375 |

在 ImageNet-mini 上，MAE 的两个模型有 1,790 张图像的分类正误不同，R16 正确分类样本数净增 160 张。CIFAR-100 上的对应数量为 762 和 108 张。配对结果来自末轮预测记录，单凭准确率之差无法确定两个模型各自纠正了多少误分类。

![CIFAR-100 上 SimCLR 的验证集正确分类数之差与测试集配对结果](../contributions/01/journal/fig14/stats.png)

<p align="center"><strong>图 7　CIFAR-100 上 SimCLR 的逐轮验证差异与末轮测试集配对结果</strong></p>

从 R8 到 R16，两种增强视图间的平均余弦相似度从 0.90597 降至 0.89941，验证集正确分类样本数却增加了 134 张。测试集上有 710 张图像的分类正误不同，正确分类样本数净增 56 张。类内与类间平均余弦距离均增加，类间距离的相对增幅更大，二者之比从 0.6492 降至 0.6241。

## 假设检验与讨论

<p align="center"><strong>表 6　预设假设的检验结果</strong></p>

各项比较使用未舍入的数值。H2 要求方向漂移 $D$ 与范数相对变化的绝对值 $|\Delta N|$ 均不超过相应容差。满足 H2 后，再对同一预训练模型的 R8、R16 分别检验 H3。经重复推理校准，本实验各项容差均为 10⁻⁶，用于区分数值误差与观测差异。

| 假设 | 数据与比较 | 判据所用结果 | 本次判定 |
|---|---|---|---|
| H1a | CIFAR-100、ImageNet-mini 的原始特征，MAE 减 SimCLR | 均匀性指标差为 −0.152826、+0.303164 | CIFAR-100 反驳，ImageNet-mini 支持 |
| H1b | 同上 | 类内外余弦距离比差为 −0.024095、+0.092045 | CIFAR-100 反驳，ImageNet-mini 支持 |
| H2 | 四组 LP 与相应原始特征比较 | 四组 D 与 ΔN 均为零 | 四组支持 |
| H3 | CIFAR-100 SimCLR 的 R8、R16 分别减 LP | 漂移差 +0.436997、+0.489700 | R8、R16 均支持 |
| H3 | CIFAR-100 MAE 的 R8、R16 分别减 LP | 漂移差 +0.527155、+0.535677 | R8、R16 均支持 |
| H3 | ImageNet-mini SimCLR 的 R8、R16 分别减 LP | 漂移差 +0.417276、+0.431992 | R8、R16 均支持 |
| H3 | ImageNet-mini MAE 的 R8、R16 分别减 LP | 漂移差 +0.628767、+0.657053 | R8、R16 均支持 |
| H4 | CIFAR-100 SimCLR 的 R16 减 R8 | 漂移差 +0.052704 | 支持 |
| H4 | CIFAR-100 MAE 的 R16 减 R8 | 漂移差 +0.008522 | 支持 |
| H4 | ImageNet-mini SimCLR 的 R16 减 R8 | 漂移差 +0.014716 | 支持 |
| H4 | ImageNet-mini MAE 的 R16 减 R8 | 漂移差 +0.028286 | 支持 |

### 原始表征几何与下游分类性能

SimCLR 的对比损失作用于投影空间 [1，§4.2]。对齐性分析考察同一图像的不同增强视图 [7]。本实验考察投影前的 CLS 特征，并依据类别标签划分同类和异类图像对。ImageNet-mini 上两项几何指标的排序均符合预期，而 CIFAR-100 上的排序均与预期相反。增强视图的一致性与不同图像间的类别关系涉及不同的样本对。

Kolesnikov 等 [3，表 1] 发现，冻结特征后的线性分类性能排序会随骨干架构而变。本实验固定架构后，两个模型的排序仍随评估数据集而变。MAE 原论文 [2] 比较了线性探针和开放部分骨干层训练的效果。在本实验中，允许注意力投影矩阵参与低秩适配后，CIFAR-100 上 MAE 与 SimCLR 的相对优势也发生了变化。

八组 LoRA 的验证准确率均高于相应的 LP，其中六组的类内外余弦距离比下降。其余两组均为 ImageNet-mini 上的 SimCLR，距离比从 0.688 升至 0.746 和 0.739，验证准确率从 45.26% 提高至 53.97% 和 53.76%。由此可见，距离比下降并非分类准确率提高的必要条件。

### 输入分辨率对表征几何的影响

CIFAR-100 图像从 32 × 32 像素放大至 224 × 224 像素，ImageNet-mini 图像的原始尺寸为 224 × 224 像素。两个数据集的类别构成和每类样本数也不同。为单独考察分辨率的影响，我们固定模型权重，对 ImageNet-mini 的 10,000 张验证图像分别采用两种输入。第一种使用原图，第二种先用双三次插值将图像缩小至 32 × 32 像素，再放大至 224 × 224 像素。

![两种输入下的均匀性与类内外余弦距离比](../contributions/01/journal/fig15/stats.png)

<p align="center"><strong>图 8　分辨率变化对均匀性和类内外余弦距离比的影响</strong></p>

经降采样再放大后，MAE 减 SimCLR 的均匀性指标差从 +0.303163 变为 −0.089083，距离比之差从 +0.092045 缩小至 +0.000652。原始分辨率下各模型的指标与 H1 检验值相差均小于 10⁻⁶。

降低有效分辨率后，只有均匀性指标重现了 CIFAR-100 上的排序。缩放同时改变图像细节与插值痕迹，分辨率变化只能解释部分跨数据集差异。

### 权重更新与表征变化

Barlow Twins 约束两个增强视图间的互相关矩阵 [8]，本文的特征能量谱描述单组完整图像特征的方差分布。Dong 等 [6] 研究了权重空间的低秩残差，LoRA 则直接限制参数增量的秩 [4，§4.1]。这些约束作用的对象与分类头前的特征矩阵不同。

在 R8 和 R16 下，解释九成输出特征方差所需的维数均远大于 16（表 4）。从 R8 到 R16，样本方向漂移均增大，验证准确率却有升有降（表 5）。因此，适配器参数的秩不足以预测输出特征的有效维数或分类收益。

## 局限与结论

### 研究局限

所有实验均采用随机种子 42，LoRA 的秩仅比较 8 和 16，因而无法估计不同随机初始化带来的波动。两种预训练模型的数据来源、训练轮数和优化设置不同。ImageNet-mini 上的两种 LoRA 实现还存在投影位置及训练精度差异，CIFAR-100 上 SimCLR 的两个秩在不同计算环境中训练。模型之间的性能差异反映了这些条件的综合影响。

CIFAR-100 重新划分了全部样本，与官方划分的评估条件不同。ImageNet-mini 的样本中有 96.068% 来自前三个训练分片，可能受到数据排列顺序的影响。与 Kumar 等 [5] 的跨分布评估不同，本文在各数据集上分别训练和评估模型，结论限于相应的数据划分。

[MAE 模型卡](https://huggingface.co/timm/vit_base_patch16_224.mae)显示，该模型在 ImageNet-1K 上接受过自监督预训练。ImageNet-mini 的训练、验证和测试样本均源自 ImageNet-1K 的训练分片。验证和测试图像未参与下游训练，但可能在无标签预训练阶段出现过。测试结果因此衡量下游留出集上的分类性能。

### 结论与后续实验

两种预训练模型的几何指标和线性分类性能均随数据集变化。MAE 在两个数据集上的特征方差都更集中，但在 CIFAR-100 上，移除解释 97.85% 训练方差的前十个主方向并重新训练分类头后，验证准确率仍达到 55.83%。高方差方向以外的特征仍包含类别信息。

四组线性探针均保留了原始表征的平均范数和样本方向，分类性能均优于相同训练轮数下的随机初始化基线。八组 LoRA 的验证准确率和方向漂移均高于线性探针。将秩从 8 提高到 16 后，四组实验的方向漂移均增大，三组验证准确率提高，ImageNet-mini 上的 SimCLR 则下降了 0.21 个百分点。

后续实验可统一低秩适配的投影位置和训练精度，使用多个随机种子估计不同秩下的性能波动，并比较预设训练轮数和早停策略对结果的影响。

## 附录 A　分类与表征指标总表

验证和测试两列为末轮 Top-1 准确率。其余指标均在验证集上计算。R 为类内外余弦距离比，A 为对齐损失，U 为均匀性指标，D 为方向漂移，O 为前十维主子空间重叠度，E(10) 为前十个主方向的能量占比。横线表示不适用。

### CIFAR-100

| 模型与方法 | 验证 | 测试 | R | A | U | D | O | E(10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SimCLR 原始特征 | — | — | 0.741 | 0.028 | -0.398 | — | — | 46.7% |
| SimCLR LP | 68.68% | 68.90% | 0.741 | 0.028 | -0.398 | 0.000 | 1.000 | 46.7% |
| SimCLR R8 | 79.18% | 79.55% | 0.649 | 0.188 | -2.446 | 0.437 | 0.275 | 29.5% |
| SimCLR R16 | 81.42% | 80.48% | 0.624 | 0.201 | -2.595 | 0.490 | 0.239 | 29.6% |
| MAE 原始特征 | — | — | 0.716 | 0.005 | -0.551 | — | — | 97.9% |
| MAE LP | 59.00% | 58.58% | 0.716 | 0.005 | -0.551 | 0.000 | 1.000 | 97.9% |
| MAE R8 | 80.25% | 79.80% | 0.570 | 0.210 | -2.670 | 0.527 | 0.379 | 68.7% |
| MAE R16 | 81.82% | 81.60% | 0.540 | 0.206 | -2.728 | 0.536 | 0.384 | 67.9% |
| 随机初始化 | 36.25% | 35.83% | 0.875 | 0.567 | -3.749 | — | — | 22.5% |

### ImageNet-mini

| 模型与方法 | 验证 | 测试 | R | A | U | D | O | E(10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SimCLR 原始特征 | — | — | 0.688 | 0.012 | -0.661 | — | — | 37.7% |
| SimCLR LP | 45.26% | 45.54% | 0.688 | 0.012 | -0.661 | 0.000 | 1.000 | 37.7% |
| SimCLR R8 | 53.97% | 53.99% | 0.746 | 0.248 | -2.776 | 0.417 | 0.328 | 17.4% |
| SimCLR R16 | 53.76% | 54.17% | 0.739 | 0.273 | -2.889 | 0.432 | 0.286 | 17.7% |
| MAE 原始特征 | — | — | 0.780 | 0.004 | -0.358 | — | — | 94.6% |
| MAE LP | 48.27% | 48.47% | 0.780 | 0.004 | -0.358 | 0.000 | 1.000 | 94.6% |
| MAE R8 | 58.30% | 58.02% | 0.643 | 0.264 | -2.990 | 0.629 | 0.413 | 45.6% |
| MAE R16 | 59.20% | 59.62% | 0.630 | 0.288 | -3.039 | 0.657 | 0.420 | 47.8% |
| 随机初始化 | 5.68% | 5.75% | 0.959 | 0.734 | -3.826 | — | — | 10.3% |

ImageNet-mini 上 SimCLR 的视图增强方式与其余实验不同，A 仅用于比较同一数据集和预训练模型下的适配方法。

<a id="github-teamwork"></a>

## 附录 B　小组分工与项目协作

<a href="https://github.com/Truman-min-show/ssl-representation-lab/graphs/contributors"><img width="300" src="../contributions/01/team/contributors/stats.png" alt="11 位成员的贡献者列表"></a>

全组 11 名成员分别研读文献，通过 GitHub 提交代码、实验记录和文稿。截至北京时间 2026 年 12 月 30 日 17 时 03 分，主分支已合并 [40 个拉取请求](https://github.com/Truman-min-show/ssl-representation-lab/tree/ad6f5cb2f10044a7225c1b57609637c29ebac866)。

<p align="center"><strong>表 B1　成员分工与主要成果</strong></p>

| 成员 | 主要职责 | 交付成果与协作内容 | 相关 PR |
|---|---|---|---|
| [01](../notes/01.md) | 组长、实验设计 | 制定假设，统筹进度，完成三组预训练模型的下游实验、两项监督基线、对照实验、假设检验与定稿。 | [#4](https://github.com/Truman-min-show/ssl-representation-lab/pull/4) [#31](https://github.com/Truman-min-show/ssl-representation-lab/pull/31) [#34](https://github.com/Truman-min-show/ssl-representation-lab/pull/34) |
| [02](../notes/02.md) | MAE 结果分析 | 复核 CIFAR-100 上 MAE 的四组结果，编写分析脚本，绘制验证曲线与特征能量谱。 | [#6](https://github.com/Truman-min-show/ssl-representation-lab/pull/6) [#42](https://github.com/Truman-min-show/ssl-representation-lab/pull/42) |
| [03](../notes/03.md) | 训练工程 | 实现训练、预检、特征导出与断点恢复，核对数据和模型版本，整理运行说明。 | [#15](https://github.com/Truman-min-show/ssl-representation-lab/pull/15) [#22](https://github.com/Truman-min-show/ssl-representation-lab/pull/22) [#27](https://github.com/Truman-min-show/ssl-representation-lab/pull/27) |
| [04](../notes/04.md) | 数据与独立实验 | 设计 ImageNet-mini 子集并编写复现脚本，独立完成 SimCLR 四组实验、分析与制图。参与两轮文稿审阅，提出精简图注、统一图表标题和改进分页的建议。 | [#7](https://github.com/Truman-min-show/ssl-representation-lab/pull/7) [#17](https://github.com/Truman-min-show/ssl-representation-lab/pull/17) [#20](https://github.com/Truman-min-show/ssl-representation-lab/pull/20) |
| [05](../notes/05.md) | 协调与综述 | 参与初期分工设计，协调任务与交付形式。汇集文献笔记，撰写综述初稿，整理引文并绘制示意图。 | [#9](https://github.com/Truman-min-show/ssl-representation-lab/pull/9) |
| [06](../notes/06.md) | MAE 结果复核 | 核对 ImageNet-mini 上 MAE 的四组结果和 70 轮记录，复算奇异值谱，分析子空间与逐轮准确率差。 | [#10](https://github.com/Truman-min-show/ssl-representation-lab/pull/10) [#28](https://github.com/Truman-min-show/ssl-representation-lab/pull/28) |
| [07](../notes/07.md) | SimCLR 复核 | 分析 CIFAR-100 上的双视图一致性，逐图比较两种秩的分类错误并制图。 | [#30](https://github.com/Truman-min-show/ssl-representation-lab/pull/30) |
| [08](../notes/08.md) | 数据与模型接口 | 实现数据加载与预训练模型接口，核验权重来源，按像素复查 CIFAR-100 的跨集重复图像。 | [#11](https://github.com/Truman-min-show/ssl-representation-lab/pull/11) [#19](https://github.com/Truman-min-show/ssl-representation-lab/pull/19) |
| [09](../notes/09.md) | 指标与可视化 | 实现分类与表征指标、分块距离计算和样本配对，编写降维、谱分析与绘图程序。 | [#8](https://github.com/Truman-min-show/ssl-representation-lab/pull/8) |
| [10](../notes/10.md) | 监督学习基线 | 在两套数据上独立完成随机初始化重复训练，整理训练曲线、测试结果与表征统计。 | [#37](https://github.com/Truman-min-show/ssl-representation-lab/pull/37) [#43](https://github.com/Truman-min-show/ssl-representation-lab/pull/43) |
| [11](../notes/11.md) | 实验报告统稿 | 统稿实验报告，梳理实验设置、表征几何、秩差异及假设检验，编制运行来源表，撰写文献短稿。 | [#14](https://github.com/Truman-min-show/ssl-representation-lab/pull/14) [#25](https://github.com/Truman-min-show/ssl-representation-lab/pull/25) |

![主分支累计参与人数与每日合并请求数](../contributions/01/journal/figB1/stats.png)

<p align="center"><strong>图 B1　主分支累计参与人数与每日合并请求数</strong></p>

成员通过 [GitHub Issues](https://github.com/Truman-min-show/ssl-representation-lab/issues/13) 协调任务，交叉核对数据与结果。GitHub Actions 执行回归测试，小组使用 Codex 辅助代码检查、结果复算与文稿修订。

<a id="repetition"></a>
## 附录 C　随机初始化基线的重复实验

为考察过拟合现象能否重现，我们将主实验与[独立完成的重复实验](../contributions/10/operator10/README.md)进行比较。每个数据集的两次运行使用相同划分和随机种子 42，以 FP32 精度训练全部参数。AdamW 的学习率为 0.0003，有效批量为 128。训练准确率按各批次累计，验证准确率按每轮结束时的模型计算，测试集只评估第 30 轮模型。

![CIFAR-100 与 ImageNet-mini 逐轮训练和验证准确率](../contributions/01/journal/figC1/stats.png)

<p align="center"><strong>图 C1　两套数据上随机初始化模型的训练与验证准确率</strong></p>

<p align="center"><strong>表 C1　随机初始化模型的验证峰值及第 30 轮的分类与表征指标</strong></p>

| 数据集 | 运行 | 峰值（轮次） | 训练 | 验证 | 测试 | R | U | k₉₀ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 | [主实验](../contributions/10/cf_random/run.json) | 36.98%（16） | 97.03% | 36.25% | 35.83% | 0.8752 | −3.7491 | 138 |
| CIFAR-100 | [重复实验](../contributions/10/cf_random_operator10/run.json) | 36.68%（25） | 96.04% | 35.58% | 34.80% | 0.8718 | −3.6955 | 132 |
| ImageNet-mini | [主实验](../contributions/10/im_random/run.json) | 7.44%（12） | 99.01% | 5.68% | 5.75% | 0.9592 | −3.8263 | 341 |
| ImageNet-mini | [重复实验](../contributions/10/im_random_operator10/run.json) | 7.74%（11） | 99.08% | 6.05% | 5.68% | 0.9563 | −3.7997 | 340 |

四次训练中，末轮训练准确率均超过 96%。在 CIFAR-100 上，重复实验的验证峰值比主实验晚 9 轮，末轮验证和测试准确率分别低 0.67 和 1.03 个百分点。在 ImageNet-mini 上，两次验证准确率从峰值到末轮分别下降 1.76 和 1.69 个百分点，末轮测试准确率只差 0.07 个百分点。

两套数据上，主实验与重复实验的类内外余弦距离比均随训练上升。该比值在 CIFAR-100 上从 0.8363 升至约 0.87，在 ImageNet-mini 上从 0.8908 升至约 0.96。两种数据集的差异也体现在特征谱上。训练后，ImageNet-mini 上解释九成特征方差所需的主成分数超过了 CIFAR-100 的两倍。

主实验与重复实验使用的代码版本和计算环境有所不同。两组重复实验都曾从检查点恢复，但各自的验证准确率在第 1 轮就已与主实验不同。现有记录无法分离恢复训练的影响，也无法估计不同随机种子间的变异。

## 参考文献与实验复现

文献编号与[文献综述](../review/literature.md)和[参考文献索引](../review/references.md)一致。各项实验的代码版本与训练配置见[实验来源表](run-sources.md)。

| 内容 | 资料 |
|---|---|
| 实验设置 | [数据与权重](../docs/sources.md) · [数据划分](../status/03.md) · [训练方法](../docs/run.md) · [指标定义](../docs/metrics.md) |
| 分类与表征 | [实验总表](../audit/observed.csv) · [不同秩的指标差](../audit/rank.csv) · [测试集配对计数](../audit/test-pairs.csv) · [近邻分析](../contributions/04/interpretation/README.md) |
| 假设检验 | [预设假设](../hypotheses.md) · [检验结果](../audit/validation.md) · [CIFAR-100](../audit/cf-stage.md) · [ImageNet-mini](../audit/im04-stage.md) |
| 事后分析 | [主成分投影](../audit/probe-axes.md) · [分类头重训练](../audit/probe-refit.json) · [线性 CKA](../audit/cka.md) · [分辨率对照](../audit/resolution.md) |
| 补充实验 | [同种子重复实验核验](../audit/verify_repetition.py) · [统计图绘制](plot_journal.py) |
| 复现方法 | [指标核验与图表绘制](../audit/README.md) · [逐轮验证分析](../contributions/06/analysis06.py) |

ImageNet-mini 的 SimCLR 实验公开了配置、训练曲线和统计结果，原训练脚本未公开。仓库的联合 QKV 实现无法直接复现其独立 Q、V 适配过程。重新拟合二维投影需要原始高维特征，重新计算主子空间重叠度还需高维特征或相应的右奇异向量。
