# ImageNet-mini 上的 MAE 实验结果

**06 主责，01 执行。** 根据 [06 的移交](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8175419724)及 [01 的接手记录](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8176085482)，四组计算均已完成。请 06 用本人 PR 复核特征与分类头的奇异值谱、前 10 维子空间及分类指标并提交图表解读。11 引用时按运行 ID 计一次。

## 末轮结果

同一批 10,000 张验证图像上，r8、r16 的 Top-1 分别比 LP 高 10.03 和 10.93 个百分点。r16 比 r8 高 0.90 个百分点，但宏平均 AUC 略低。单个种子只能说明这次运行中的差异。

| 运行编号与配置 | 验证 Top-1 | 验证宏 F1 | 验证宏 OvR AUC | 最终测试 Top-1 |
|---|---:|---:|---:|---:|
| [im_mae_raw](im_mae_raw/run.json) | — | — | — | — |
| [im_mae_lp](im_mae_lp/run.json) | 48.27% | 0.4777 | 0.9872 | 48.47% |
| [im_mae_r8](im_mae_r8/run.json) | 58.30% | 0.5812 | 0.9901 | 58.02% |
| [im_mae_r16](im_mae_r16/run.json) | 59.20% | 0.5897 | 0.9898 | 59.62% |

raw 只做冻结推理。按[实验协议](../../docs/protocol.md)固定使用末轮模型，验证指标见 [summary.json](summary.json) 的 `runs[].metrics`，各组 `run.json` 的 `final_test` 单列 10,000 张测试图像上的最终评估。r8 和 r16 的验证峰值分别出现在第 6 轮（60.61%）和第 7 轮（60.72%），此后训练准确率继续上升，末轮验证准确率却分别回落了 2.31 和 1.52 个百分点。峰值仅供检查训练过程。

## 01 的假设复核

以 `im_mae_raw` 为共同参照，按 [训练前 v1.0 判据](https://github.com/Truman-min-show/ssl-representation-lab/blob/714e813d516658f02f94ed785c11080a21be5368/hypotheses.md)用未舍入值判定。漂移 D 为 1 减同一图像前后 CLS 的平均余弦相似度。重叠度取中心化特征的前 10 个右奇异向量所张成的子空间，能量按奇异值平方的累计占比计算。

| 方法 | 平均范数 | 漂移 D | 前 10 维重叠度 | 前 10 维能量 | 前 50 维能量 |
|---|---:|---:|---:|---:|---:|
| raw | 16.9099 | — | — | 94.58% | 97.83% |
| LP | 16.9099 | 0.000000 | 1.000000 | 94.58% | 97.83% |
| r8 | 23.0433 | 0.628767 | 0.413255 | 45.58% | 67.96% |
| r16 | 23.6887 | 0.657053 | 0.420427 | 47.79% | 69.37% |

- **H2 支持。** 两次 raw 推理的方向和范数误差均为零，两个容差均取 10⁻⁶。LP 末轮独立重提的验证特征与 raw 逐元素相同。
- **H3 两个秩均支持。** r8 和 r16 的漂移都超过 LP，差值均大于方向容差。
- **H4 本次支持。** D(r16) − D(r8) = +0.028286。r16 的逐样本方向变化更大，但前 10 维子空间的重叠度稍高，两项指标衡量的变化不同。

原始表征的跨模型对照见 [01 的 im04 复核](../../audit/im04-stage.md)。[04 的 SimCLR](../04/README.md) 使用独立 Q、V 和 FP16 混合精度，本组使用联合 QKV 和 FP32。跨组比较需保留这些差异，不能将性能差异只归因于预训练目标。

## 版本与运行方式

- 采用 [im04 原划分](../../tools/im04/README.md)，1,000 类各 80 张训练、10 张验证、10 张测试，共 100,000 张。统一索引摘要以 `988fc2da` 开头。使用 [timm 的 MAE ViT-B/16 权重](https://huggingface.co/timm/vit_base_patch16_224.mae/blob/9085cfddecbe125d73b95d25b7d4eb4832f216fa/model.safetensors)。图像缩放至 224 × 224，按 ImageNet 均值与标准差归一化。整图推理不遮挡，取末层归一化后、分类头前的 768 维 CLS。
- 使用 [b561d96 的工程](https://github.com/Truman-min-show/ssl-representation-lab/tree/b561d9649dd4e250ac4024e348a8c3249a169b5a) 运行独立 `trial`，早于 [#22 的统一版本锁](https://github.com/Truman-min-show/ssl-representation-lab/pull/22)。`summary.json` 保留软件版本、实际资源和代码归档摘要。`manifest_sha256` 是本包独立清单的摘要。该目录不进入五包自动汇总。
- 先完成 raw 和 LP，再将两个秩分开并行调度，各自从同一冻结权重初始化，独立保存断点，共用相同 raw 参照。按原工程分别完成每行并校验后合并分析。四组验证样本 ID、标签与绘图选样完全一致。
- 三个训练组均用 AdamW、权重衰减 0.01、有效批量 128、FP32、种子 42。LP 仅训练分类头，学习率 0.001，30 轮。LoRA 使用微批量 8，累积 16 次，学习率 0.0005，20 轮。在全部 12 层 `attn.qkv` 联合投影注入适配器，同时训练分类头。α 分别取 8、16，α/r 均为 1，dropout 为 0。

## 可复核证据

| 方法 | 验证统计 | 完整谱 | 训练曲线 | 固定样本投影 |
|---|---|---|---|---|
| raw | [统计](im_mae_raw/stats.csv) | [特征](im_mae_raw/spectrum.csv) | — | [t-SNE](im_mae_raw/tsne.png)、[UMAP](im_mae_raw/umap.png) |
| LP | [统计](im_mae_lp/stats.csv) | [特征](im_mae_lp/spectrum.csv)、[分类头](im_mae_lp/head_spectrum.csv) | [逐轮 Top-1](im_mae_lp/curve.csv) | [t-SNE](im_mae_lp/tsne.png)、[UMAP](im_mae_lp/umap.png) |
| r8 | [统计](im_mae_r8/stats.csv) | [特征](im_mae_r8/spectrum.csv) | [逐轮 Top-1](im_mae_r8/curve.csv) | [t-SNE](im_mae_r8/tsne.png)、[UMAP](im_mae_r8/umap.png) |
| r16 | [统计](im_mae_r16/stats.csv) | [特征](im_mae_r16/spectrum.csv) | [逐轮 Top-1](im_mae_r16/curve.csv) | [t-SNE](im_mae_r16/tsne.png)、[UMAP](im_mae_r16/umap.png) |

每组统计覆盖 45,000 对同类和 49,950,000 对异类无序验证样本。投影图固定每类 2 张，共 2,000 张，只用于辅助观察。raw 与 LP 的特征一致，对应投影相同。01 已核对各行文件摘要、预测与标签顺序、验证和测试分类指标、末轮曲线及能量谱。样本、逐图输出、模型参数和完整日志保留在本地。
