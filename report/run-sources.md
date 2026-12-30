# 11 · 运行与证据来源表

四个预训练包均以独立结果提交。ImageNet-mini 的 SimCLR 由 04 执行，MAE 由 01 接手，06 完成[独立分析 #28](https://github.com/Truman-min-show/ssl-representation-lab/pull/28)。CIFAR-100 的[八项计算](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8184882619)由 01 接手，见 [SimCLR #29](https://github.com/Truman-min-show/ssl-representation-lab/pull/29) 和 [MAE #32](https://github.com/Truman-min-show/ssl-representation-lab/pull/32)。同一编号的提取、复核和分析只统计一次。[总表](../audit/observed.csv)已核对 18 项。[实验协调表](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735) · [运行清单](../packets.json)

| 运行编号 | 主责 | 已知执行者 | 划分与实际配置 | 证据及可比范围 |
| --- | --- | --- | --- | --- |
| `cf_mae_raw` | 02 | 01 复核并执行包内提取 | 修订 `cf`，`770b6f3`，FP32 冻结推理 | [包内提取](../contributions/02/cf_mae_raw/run.json)，[同批复核 #23](https://github.com/Truman-min-show/ssl-representation-lab/pull/23) 用于 H1，包内 raw 用于 H2–H4 |
| `cf_mae_lp` | 02 | 01 | 修订 `cf`，`770b6f3`，FP32，仅分类头 | [末轮记录](../contributions/02/cf_mae_lp/run.json)，[独立重提与复算](../audit/cf-lp.json)，与本包 raw 对照 |
| `cf_mae_r8` | 02 | 01 | 修订 `cf`，`770b6f3`，FP32，联合 QKV 秩 8 | [末轮记录](../contributions/02/cf_mae_r8/run.json)，同包 raw、LP 与 R16 对照 |
| `cf_mae_r16` | 02 | 01 | 修订 `cf`，`770b6f3`，FP32，联合 QKV 秩 16 | [末轮记录](../contributions/02/cf_mae_r16/run.json)，同包 raw、LP 与 R8 对照 |
| `im_simclr_raw` | 04 | 04 独立实验，01 复核 | `im04`，FP32 冻结推理 | [#20](https://github.com/Truman-min-show/ssl-representation-lab/pull/20) 的包内参照。跨检查点比较采用 [#21](https://github.com/Truman-min-show/ssl-representation-lab/pull/21) 复核数值 |
| `im_simclr_lp` | 04 | 04 | `im04`，FP32，仅分类头 | [#20](https://github.com/Truman-min-show/ssl-representation-lab/pull/20)，包内 H2 校验 |
| `im_simclr_r8` | 04 | 04 | `im04`，Q、V 独立注入，FP16 混合精度 | [#20](https://github.com/Truman-min-show/ssl-representation-lab/pull/20)，与同包 raw、LP 和 R16 对照 |
| `im_simclr_r16` | 04 | 04 | `im04`，Q、V 独立注入，FP16 混合精度 | [#20](https://github.com/Truman-min-show/ssl-representation-lab/pull/20)，与同包 raw、LP 和 R8 对照 |
| `im_mae_raw` | 06 | 01 代跑 | `im04`，`b561d96`，FP32 冻结推理 | [#24](https://github.com/Truman-min-show/ssl-representation-lab/pull/24) 的包内参照。跨检查点对照见 [#21](https://github.com/Truman-min-show/ssl-representation-lab/pull/21) |
| `im_mae_lp` | 06 | 01 代跑 | `im04`，`b561d96`，FP32，仅分类头 | [#24](https://github.com/Truman-min-show/ssl-representation-lab/pull/24)，包内 H2 校验 |
| `im_mae_r8` | 06 | 01 代跑 | `im04`，`b561d96`，联合 QKV，FP32 | [#24](https://github.com/Truman-min-show/ssl-representation-lab/pull/24)，与同包 raw、LP 和 R16 对照 |
| `im_mae_r16` | 06 | 01 代跑 | `im04`，`b561d96`，联合 QKV，FP32 | [#24](https://github.com/Truman-min-show/ssl-representation-lab/pull/24)，与同包 raw、LP 和 R8 对照 |
| `cf_simclr_raw` | 07 | 01 复核并执行包内提取 | 修订 `cf`，`770b6f3`，FP32 冻结推理 | [包内提取](../contributions/07/cf_simclr_raw/run.json)，[同批复核 #23](https://github.com/Truman-min-show/ssl-representation-lab/pull/23) 用于 H1，包内 raw 用于 H2–H4 |
| `cf_simclr_lp` | 07 | 01 | 修订 `cf`，`770b6f3`，FP32，仅分类头 | [末轮记录](../contributions/07/cf_simclr_lp/run.json)，[独立重提与复算](../audit/cf-lp.json)，与本包 raw 对照 |
| `cf_simclr_r8` | 07 | 01 | 修订 `cf`，`770b6f3`，FP32，联合 QKV 秩 8 | [末轮记录](../contributions/07/cf_simclr_r8/run.json)，同包 raw、LP 与 R16 对照 |
| `cf_simclr_r16` | 07 | 01 | 修订 `cf`，`770b6f3`，FP32，联合 QKV 秩 16 | [末轮记录](../contributions/07/cf_simclr_r16/run.json)，与 R8 分开运行，共用本包 raw，保留实际环境差异 |
| `im_random` | 10 | 01 接手 | `im04`，`770b6f3`，FP32，全参监督训练 | [零点交接](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8191424249)，已核验[训练前表征](../contributions/10/im_random/initial/stats.csv)与[第 30 轮](../contributions/10/im_random/run.json) |
| `cf_random` | 10 | 01 接手 | 修订 `cf`，`770b6f3`，FP32，全参监督训练 | [零点交接](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8191424249)，已核验[训练前表征](../contributions/10/cf_random/initial/stats.csv)与[第 30 轮](../contributions/10/cf_random/run.json) |

`im04` 统一索引摘要以 `988fc2da` 开头，修订 `cf` 摘要以 `f4546208` 开头。04 独立实验使用原 CSV 划分，事后重建的统一索引用于验证样本一致性。03 的统一配置已入库，既有独立结果以实际执行版本为准。[版本锁](../lock.json) · [04 数据记录](../contributions/04/summary.json) · [03 交接记录](../status/03.md)

CIFAR-100 两个 raw 的 01 复核提供 H1 证据，01 负责两包计算与证据，02 已补充[曲线与特征谱复核](../contributions/02/analysis02.py)（[#42](https://github.com/Truman-min-show/ssl-representation-lab/pull/42)），07 已交[双视图与分类错误分析](../contributions/07/review07.md)。ImageNet-mini 的 H1 使用 01 按同一输入复核的两个 raw，04 和 06 的 H2–H4 分别按实际配置在包内判定。两个随机基线用于收敛、分类与训练前后特征几何对照。本表采用 01 交回的[两个基线](../contributions/10/README.md)。[接手后的结果 #33](https://github.com/Truman-min-show/ssl-representation-lab/pull/33)已按第 30 轮核验并合入。同一编号只统计一次。[CIFAR-100 阶段复核](../audit/cf-stage.md) · [ImageNet-mini 阶段复核](../audit/im04-stage.md) · [06 包内复核](../contributions/06/README.md) · [02 包内复核](../contributions/02/README.md) · [07 包内复核](../contributions/07/README.md)

## 两套数据的随机初始化重复实验

附录 C 将 01 执行的主实验（`770b6f3`）与 [10 独立执行的重复实验](../contributions/10/operator10/README.md)（`b561d96`）并列。各数据集的两次训练使用相同划分和种子 42，均在第 30 轮评估测试集。

| 运行 | 主实验 | 重复实验 | 训练恢复位置 |
|---|---|---|---|
| `cf_random` | [主实验记录](../contributions/10/cf_random/run.json) | [重复记录](../contributions/10/cf_random_operator10/README.md) · [#43](https://github.com/Truman-min-show/ssl-representation-lab/pull/43) | 重复实验第 21 轮后 |
| `im_random` | [主实验记录](../contributions/10/im_random/run.json) | [重复记录](../contributions/10/im_random_operator10/README.md) · [#37](https://github.com/Truman-min-show/ssl-representation-lab/pull/37) | 重复实验第 9、13 轮后 |

18 项主表及假设检验沿用原记录。运行 `python audit/verify_repetition.py` 可核对数据划分、训练配置、逐轮记录、测试指标和特征谱。
