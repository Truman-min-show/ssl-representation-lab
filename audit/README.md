# 独立实验的复核与汇总

[实验报告](../report/experiment.md) · [来源与分工](../report/run-sources.md) · [训练前假设](../hypotheses.md) · [假设校验](validation.md)

## 如何读表

一行对应 [packets.json](../packets.json) 中的一个运行编号。四个预训练包分别有 raw、LP、R8、R16。另两行是从随机初始化开始的监督训练。两次冻结复核、重复推理和同一批结果的补充分析均不增加运行行数。独立实验按当时的程序与配置保留，未补套后来发布的统一版本锁。

| 表格 | 统计单位 | 读数方法 |
|---|---|---|
| [observed.csv](observed.csv) | 一行一次运行 | `owner` 为原分工，`operator` 为执行者，`evidence` 指向本仓库的配置、曲线、谱与投影。来源为各自代码版本或原程序摘要。18 项独立结果均已有对应证据。 |
| [rank.csv](rank.csv) | 一行一对秩 | 所有差值均取 R16 减 R8。验证逐轮胜负按答对张数统计，`delta_val_last5` 为第 16 至 20 轮的验证 Top-1 差值均值。H4 只看相对本包 raw 的末轮漂移差。 |
| [test-pairs.csv](test-pairs.csv) | 一行一对秩 | 对齐同一测试集上两个末轮模型的预测。两者均对、仅 R8 对、仅 R16 对、两者均错四类互斥。最后三列按每类的正确张数比较。 |

准确率、AUC、宏 F1 与能量占比均以比例记录，准确率差乘 100 换算为百分点。分类取末轮，峰值只描述过程。空值表示不适用，如 raw 没有分类头，随机初始化没有自监督检查点供配对。几何统计均取验证集，`ratio_cos` 为类内与类间平均余弦距离之比，`drift` 为同一图像相对本包 raw 的平均余弦距离，`feat_k90` 为中心化特征谱累计能量首次达到 90% 所需的维数。分类头权重不中心化。详见[指标说明](../docs/metrics.md)。

H1 比较两个检查点在同环境的[同图输入](cf-stage.md)，ImageNet-mini 的复核见[另一份记录](im04-stage.md)。H2–H4 和总表使用各包自身的 raw。跨环境的细微差值单列在[校验表](validation.md)，不混入重复推理误差。

[训练前判据](../hypotheses.md)中的 `summary/rank.csv` 和 `delta_16_minus_8` 属于统一包接口。本目录的 `rank.csv` 用 `delta_drift` 保存相同定义的漂移差。仓库检查显示的收包数仅统计 `inbox/`，不会把这些独立实验计为统一包。

## 在仓库根目录复算

以下命令仅依赖 Python 3.11 标准库，不启动训练。第一条核对假设与公开表格，第二条从原始汇总、曲线和各维奇异值重算总表与秩差，并检查测试配对计数能否还原两列测试 Top-1。第三条在内存中复算谱截断、逐轮秩差和方向判据，并用调换计数和重复运行的反例检验检查程序。

```sh
python audit/verify_validation.py
python audit/compare.py
python audit/test_comparison.py
```

当真实结果更新时，先核对来源、运行编号和证据，再对前两条命令分别追加 `--write` 更新表格。另行复核手写解读、图表和假设边界。用[项目环境](../docs/run.md)重绘图 1、2、4 时执行以下命令，输出默认在本地 `private/` 下。

```sh
python audit/plot_im04.py --dataset cf
python audit/plot_im04.py --dataset im
```

## 三项补充对照与随机基线

以下四条命令只需标准库。随机初始化基线对应主表的两行，从头训练前保留的初始特征与末轮属于同一运行。补充对照包括阶段稿提出的两个问题和跨模型图像配对，只用训练或验证数据，不增加主表行数，也不参与预设假设判定。

```sh
python audit/verify_baselines.py
python audit/plot_probe.py
python audit/plot_resolution.py
python audit/plot_cka.py
```

- [从头训练](../contributions/10/README.md)核对种子、版本、划分、曲线、初始和末轮特征谱。用绘图环境运行 `python audit/plot_baselines.py` 可重绘训练曲线和累计能量谱。
- [线性读出](probe-axes.md)分别核对固定原头、随机移除十维对照与三类输入重拟合结果。主方向只用 48,000 张训练图估计。
- [有效分辨率](resolution.md)检查同一万张验证图的两种处理、原图复算差异与两个几何量的排序。使用绘图环境时，以上两项 `plot_*.py` 可分别加 `--out private/probe.png` 和 `--out private/resolution.png` 重绘。
- [跨检查点比较](cka.md)在相同的 6,000 张验证图上核对正误计数和线性 CKA 的分母与分子。运行 `python audit/plot_cka.py --out private/cka.png` 重绘，`python audit/cka.py --self-test` 用 NumPy 枚举小样例的全部 36 种类内置换。

## 检验能做到哪一步

[04 的图 2 和配对表述](../contributions/04/interpretation/README.md)给出 ImageNet-mini 上 SimCLR 的逐图与逐类计数。另三行由 01 在获准环境用 [rank_outcomes.py](rank_outcomes.py) 复算。脚本校验本次索引和封存文件摘要、末轮断点、样本顺序、标签与概率，只输出计数，不公开预测。持有相应归档的执行者可用以下命令查看参数。

```sh
python audit/rank_outcomes.py --help
```

公开材料可核对计数之和、两个准确率及净变化。仅凭准确率无法还原哪些图像被纠正，也不能从投影图重建高维特征。同一条训练曲线的不同轮次有关联，末五轮和逐轮胜负只描述本次波动，不当作多次独立重复。
