# 自监督视觉表征实验室

在同一批图像上比较 SimCLR 和 MAE，检验线性探针与两种秩的 LoRA 如何影响分类表现和表征几何。

**GitHub 公开仓库**　<https://github.com/Truman-min-show/ssl-representation-lab>

**[下载匿名提交包（ZIP）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.1.0/ssl-representation-lab-v1.1.0-public.zip)** · [v1.1.0 发布说明](https://github.com/Truman-min-show/ssl-representation-lab/releases/tag/v1.1.0) · [SHA-256 校验值](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.1.0/SHA256SUMS.txt)

**单独下载 PDF**　[文献综述（9 页）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.1.0/literature.pdf) · [实验报告（27 页）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.1.0/experiment.pdf) · [实验假设校验（2 页）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.1.0/validation.pdf)

[一页项目导读](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.1.0/guide.pdf) 给出阅读顺序和复核入口。实验报告附录 A 汇总 18 项实验，附录 B 记录全组的 GitHub 协作过程，[附录 C](report/experiment.md#repetition) 比较 ImageNet-mini 随机初始化基线的两次同种子训练。提交包还包含代码、实验结果、[LaTeX 源码](report/latex/README.md)和配图，离线复核步骤见 `00_阅读与复现说明.txt`。

## 小组协作

<a href="https://github.com/Truman-min-show/ssl-representation-lab/graphs/contributors"><img align="right" width="245" alt="仓库首页的 Contributors 列表，共 11 位贡献者" src="contributions/01/team/contributors/stats.png"></a>

组长统筹实验设计与进度，11 名成员均通过各自的 GitHub 账号提交研究成果。成员通过合并请求交叉审阅代码、数据划分和分析结果，详见[实验报告附录 B](report/experiment.md#github-teamwork)。

## 研究结果与复现

[文献综述](review/literature.md) · [实验报告](report/experiment.md) · [假设校验](audit/validation.md) · [实验配置与来源](report/run-sources.md) · [LaTeX 编译说明](report/latex/README.md)

两个数据集各包含两种预训练模型的四种状态和一项随机初始化基线，共 18 项实验。与线性探针相比，八组低秩适配的验证准确率均有提高。LoRA 的秩从 8 提高到 16 后，四组模型的表征方向漂移均增大，验证准确率在三组中提高，在 ImageNet-mini 的 SimCLR 实验中下降 0.21 个百分点。

[实验总表](audit/observed.csv)记录各组的配置与测量值。[秩与表征漂移](audit/rank.csv)和[样本级预测差异](audit/test-pairs.csv)分别汇总两种秩下的表征与分类结果。补充分析包括[主成分投影与线性探针重训练](audit/probe-axes.md)、[跨模型预测与表征相似性](audit/cka.md)和[输入分辨率对照](audit/resolution.md)。

### 复核统计结果

从仓库根目录运行以下命令即可复算公开统计，无需权重和图像。[统计图绘制与排版](report/latex/README.md)介绍如何从公开记录生成报告中的矢量图，投影复现条件见[复核说明](audit/README.md)。训练、预检和不同方法的切换见[运行说明](docs/run.md)。

```sh
python audit/verify_validation.py
python audit/compare.py
python audit/test_comparison.py
python audit/verify_baselines.py
python audit/verify_repetition.py
python audit/plot_probe.py
python audit/plot_resolution.py
python audit/plot_cka.py
```

公开实验记录位于 `contributions/`。以上命令按实际训练版本核对结果。[GitHub Actions](../../actions/workflows/check.yml) 另行检查统一汇总目录 `inbox/`，该目录的计数与上述 18 项实验分开统计。

### 训练与预检

按[数据和权重说明](docs/resources.md)准备输入，参考[运行说明](docs/run.md)切换数据集、预训练权重及适配方法。ImageNet-mini 采用[固定的千类子集](tools/im04/README.md)。SimCLR 采用 Meta 发布的纯 SimCLR ViT-B/16 检查点。ImageNet-mini 的 SimCLR 结果来自独立的 Q、V 适配实现，其他三组采用联合 QKV 适配。具体实现与复现条件见[版本记录](status/03.md#版本与报告对应关系)。

在仓库根目录运行 `python train.py list` 查看实验编号，运行 `python train.py verify-lock` 核对[源码版本](lock.json)。训练前使用 `preflight` 核验输入。独立实验按[原有设置和记录](docs/submit.md#独立成果)复现。

## 协作与维护

[实验协议](docs/protocol.md) · [提交步骤](docs/github.md) · [实验记录格式](docs/submit.md) · [工作约定](AGENTS.md)

后续实验通过 [Issue #13](https://github.com/Truman-min-show/ssl-representation-lab/issues/13) 登记。启动或恢复计算前，按[实验编号](docs/github.md#实验协调)核对最新进展和执行者，避免重复训练。01 可协助实验和结果复核。维护者本机在线且巡检启用时，每 30 分钟检查分支、Issue、PR 和已接手的实验。

参与者从个人分支向主分支发起合并请求，标题采用 `[编号] 变更说明`。同一请求的后续修订提交至原分支。项目组可自主调整技术路线，影响比较条件的变更须记录依据、适用范围和复核方法。仅提交获准公开的脱敏材料。

<details>
<summary>项目分工与任务记录</summary>

每名成员研读一篇论文。个人文献笔记收录于 `notes/`，研究分工见下表，实际执行情况以[实验来源表](report/run-sources.md)为准。

| 成员编号 | 研究分工 |
|---|---|
| [01](tasks/01.md) | 研究设计、实验协调、结果复核与假设检验 |
| [02](tasks/02.md) | CIFAR-100 上的 MAE 实验 |
| [03](tasks/03.md) | 训练工程、预检与版本管理 |
| [04](tasks/04.md) | ImageNet-mini 上的 SimCLR 实验 |
| [05](tasks/05.md) | 文献综述与参考文献整理 |
| [06](tasks/06.md) | ImageNet-mini 上的 MAE 实验 |
| [07](tasks/07.md) | CIFAR-100 上的 SimCLR 实验 |
| [08](tasks/08.md) | 数据划分、预训练权重与加载接口 |
| [09](tasks/09.md) | 指标计算、分析和可视化 |
| [10](tasks/10.md) | 随机初始化的监督学习基线 |
| [11](tasks/11.md) | 实验报告的组织与撰写 |

</details>

### 工程检查

在 Git 工作区使用 Node.js 22 或更高版本运行格式检查和回归测试。

```sh
node check.mjs
node --test tests/aggregate.test.mjs
```

采用[统一汇总格式](docs/handoff.md)时，`node merge.mjs --only cf_mae` 可核对指定实验组。五组文件齐备后，`node merge.mjs` 在本地生成 `summary/`。实验编号与配置对应关系见 [packets.json](packets.json)。
