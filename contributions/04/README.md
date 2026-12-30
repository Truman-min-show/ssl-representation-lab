# ImageNet-mini 上的 SimCLR 分类与表征分析

主责、实验执行与分析均为 04。四组已完成，无在跑任务，无需代跑。按 [PR #17 的复核意见](https://github.com/Truman-min-show/ssl-representation-lab/pull/17#issuecomment-8173693796) 和 [#18 的交接约定](https://github.com/Truman-min-show/ssl-representation-lab/pull/18) 提交独立成果，供 01 复核、11 写入组内报告。原实验早于统一工程发布，未使用全组版本锁。

## 给 11 的结果解读

im_simclr_raw 与 im_simclr_lp 的验证特征完全一致。末轮验证 Top-1 从 LP 的 45.26% 升至 im_simclr_r8 的 53.97% 和 im_simclr_r16 的 53.76%（表 1）。r16 的余弦漂移更大，但验证准确率低 0.21 个百分点，测试集上两者排序反转。仅用一个随机种子，无法判定升秩有稳定收益。

## 表 1　分类与表征变化

| 运行编号及证据 | 验证 Top-1 | 验证宏 F1 | 验证宏 AUC | 前 10 维能量 | 余弦漂移 | 前 10 维重叠度 | 测试 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [im_simclr_raw](im_simclr_raw/run.json) | — | — | — | 37.74% | — | — | — |
| [im_simclr_lp](im_simclr_lp/run.json) | 45.26% | 0.4470 | 0.9904 | 37.74% | 0.0000 | 1.0000 | 45.54% |
| [im_simclr_r8](im_simclr_r8/run.json) | 53.97% | 0.5367 | 0.9926 | 17.38% | 0.4173 | 0.3277 | 53.99% |
| [im_simclr_r16](im_simclr_r16/run.json) | 53.76% | 0.5336 | 0.9920 | 17.70% | 0.4320 | 0.2856 | 54.17% |

Raw 只提取特征。主表使用末轮模型在 10,000 张验证图像上的结果，逐轮验证仅用于观察训练，未按峰值选模。另用 10,000 张测试图像做最终分类评估，未用测试集调参。表中百分数的原值在 [summary.json](summary.json) 中按 0 到 1 的比例记录，metrics 对应验证集，test 对应测试集。横线表示不适用。

## 复核数据与模型

- 使用 [im04 固定子集](https://github.com/Truman-min-show/ssl-representation-lab/blob/b561d9649dd4e250ac4024e348a8c3249a169b5a/tools/im04/README.md)，取 mlnomad/imagenet-1k-224 的 train 分片 00000 至 00005。沿用 1,000 类各 80 张训练、10 张验证、10 张测试的原始划分，合计 100,000 张，无二次抽样。种子为 42。原始 CSV 与事后生成的统一索引格式不同，两份摘要分别列于 summary.json。统一索引与 [主分支登记值](https://github.com/Truman-min-show/ssl-representation-lab/blob/b561d9649dd4e250ac4024e348a8c3249a169b5a/config/sources.json) 一致。
- 使用 [Meta 发布的纯 SimCLR ViT-B/16](https://github.com/facebookresearch/SLIP#vit-base)，在 YFCC15M 上预训练 25 轮。四组使用同一权重和同一组验证样本。输入为 224 × 224 整图，按 ImageNet 均值和标准差归一化，取末层归一化后的 768 维 CLS。

## 实际训练设置

| 方法 | 更新范围 | 可训练参数 | 轮数 | 学习率 | 微批量 × 累积 | 训练精度 |
|---|---|---:|---:|---:|---:|---|
| LP | 仅分类头 | 769,000 | 30 | 0.001 | 128 × 1 | FP32 |
| LoRA r8 | 独立 Q、V 适配器及分类头 | 1,063,912 | 20 | 0.0005 | 64 × 2 | FP16 混合精度 |
| LoRA r16 | 独立 Q、V 适配器及分类头 | 1,358,824 | 20 | 0.0005 | 64 × 2 | FP16 混合精度 |

三组均用 AdamW，权重衰减 0.01，有效批量 128，评估均用 FP32。LP 缓存训练特征，末轮重新提取验证特征。LoRA 在全部 12 层注意力的 Q 和 V 上分别注入，K 冻结，α 分别为 8 和 16，α/r 均为 1，dropout 为 0。与联合 QKV、FP32 训练的对照分列，不能把跨配置的差异仅归因于秩或预训练目标。

## 图表索引

| 方法 | 验证统计 | 能量谱 | 逐轮曲线 | 同一批验证样本的降维图 |
|---|---|---|---|---|
| Raw | [统计](im_simclr_raw/stats.csv) | [特征](im_simclr_raw/spectrum.csv) | — | [t-SNE](im_simclr_raw/tsne.png)、[UMAP](im_simclr_raw/umap.png) |
| LP | [统计](im_simclr_lp/stats.csv) | [特征](im_simclr_lp/spectrum.csv)、[分类头](im_simclr_lp/head_spectrum.csv) | [曲线](im_simclr_lp/curve.csv) | [t-SNE](im_simclr_lp/tsne.png)、[UMAP](im_simclr_lp/umap.png) |
| LoRA r8 | [统计](im_simclr_r8/stats.csv) | [特征](im_simclr_r8/spectrum.csv) | [曲线](im_simclr_r8/curve.csv) | [t-SNE](im_simclr_r8/tsne.png)、[UMAP](im_simclr_r8/umap.png) |
| LoRA r16 | [统计](im_simclr_r16/stats.csv) | [特征](im_simclr_r16/spectrum.csv) | [曲线](im_simclr_r16/curve.csv) | [t-SNE](im_simclr_r16/tsne.png)、[UMAP](im_simclr_r16/umap.png) |

## 证据与局限

- 每个目录的 run.json 记录实际更新参数、耗时和峰值显存。命令针对 04 原训练脚本，脚本摘要见 summary.json。组内统一训练入口不能直接重现这套独立配置。
- stats.csv 记录验证统计。Top-1 按首选类别计算，F1 按类宏平均，AUC 对 softmax 概率按类别做一对其余再宏平均。余弦漂移为 1 减同图与 Raw 的平均余弦相似度。子空间重叠度比较中心化特征的前 10 个主方向。LP 的两项相似度因浮点舍入略超 1，核对特征完全一致后按 1 记录。其余定义见[指标说明](https://github.com/Truman-min-show/ssl-representation-lab/blob/b561d9649dd4e250ac4024e348a8c3249a169b5a/docs/metrics.md)。
- spectrum.csv 为中心化特征能量谱，LP 的 head_spectrum.csv 为未中心化分类头能量谱。curve.csv 记录逐轮训练和验证表现。使用组内分析函数及原始归档复核了四组的 52 项适用验证指标，最大绝对差小于 3 × 10⁻¹⁴。
- t-SNE 和 UMAP 采用相同的 20 个等间隔数字类别，每类取全部 10 张验证图像。四组均用同一批 200 张作图。此抽样与统一入口每类 2 张的设置不同，二维图仅辅助观察，几何指标使用全验证集。类别只按数字编号解释。
- 四组必需证据齐全。原图、逐样本索引、预测、权重及完整日志仅在本地保留。请 01 按[协调表](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735)核对跨包可比性，11 引用时保留实际配置和单种子限制。
