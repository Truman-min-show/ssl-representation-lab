# 自监督视觉表征实验室

在同一批图像上比较 SimCLR 和 MAE，检验线性探针与两种秩的 LoRA 如何影响分类表现和表征几何。

**GitHub 公开仓库**　<https://github.com/Truman-min-show/ssl-representation-lab>

**[下载匿名提交包（ZIP，约 33 MiB）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/ssl-representation-lab-v1.0.0-public.zip)** · [v1.0.0 发布说明](https://github.com/Truman-min-show/ssl-representation-lab/releases/tag/v1.0.0) · [SHA-256 校验值](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/SHA256SUMS.txt)

**单独下载 PDF**　[文献综述（9 页）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/literature.pdf) · [实验报告（26 页）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/experiment.pdf) · [实验假设校验（2 页）](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/validation.pdf)

[一页项目导读](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/guide.pdf) 给出阅读顺序和复核入口。实验报告附录 A 汇总 18 项实验，附录 B 记录全组的 GitHub 协作过程。提交包还包含代码、实验结果、[LaTeX 源码](report/latex/README.md)和配图，离线复核步骤见 `00_阅读与复现说明.txt`。

## 小组协作

<a href="https://github.com/Truman-min-show/ssl-representation-lab/graphs/contributors"><img align="right" width="245" alt="仓库首页的 Contributors 列表，共 11 位贡献者" src="contributions/01/team/contributors/stats.png"></a>

全组 11 名成员均通过自己的 GitHub 账号提交了成果。组长协调进度，组员在同一仓库中交接文献、代码与实验记录，并通过交叉复核改进数据划分。具体过程见[实验报告附录 B](report/experiment.md#github-teamwork)。

[检查与汇总](../../actions/workflows/check.yml) · [待合并任务](../../pulls) · [实验协议](docs/protocol.md) · [数据和权重](docs/resources.md) · [交接格式](docs/submit.md)

**项目协作统一在 GitHub。** [Issues](https://github.com/Truman-min-show/ssl-representation-lab/issues) 记录分工确认、调整、问题与决定，[Pull Requests](https://github.com/Truman-min-show/ssl-representation-lab/pulls) 提交所有文件并跟进修改。微信群只发入口和提醒，不收作业、进度或截图。先读 [提交步骤](docs/github.md)，再点下方编号。

**[先查 #13 协调表与最新回复](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735)**。01 可协助实验与复核。开跑、接手、暂停、完成均按[运行编号交接](docs/github.md#实验协调)。维护者本机在线且巡检启用时，每 30 分钟检查 PR、分支、Issue 和已接手的实验，合格 PR 直接合并。协调以最新回复为准，不必等巡检。

## 实验结果与复核入口

[文献综述](review/literature.md) · [实验报告](report/experiment.md) · [假设校验](audit/validation.md) · [运行来源](report/run-sources.md) · [单栏 LaTeX 与编译说明](report/latex/README.md)

**已核对 18 项独立实验。** 两个数据集各有 2 份预训练检查点 × 4 种状态和 1 项随机初始化基线。[运行总表](audit/observed.csv)按编号去重，记录原分工、实际执行者、训练版本、指标和证据位置。[四组秩差](audit/rank.csv)和[测试正误配对](audit/test-pairs.csv)分别回答方向变化与分类变化的问题。补充分析见[主方向与分类头重拟合](audit/probe-axes.md)、[逐图预测与跨模型相似性](audit/cka.md)和[同图分辨率对照](audit/resolution.md)。

从仓库根目录运行以下命令即可复算公开统计，无需权重和图像。曲线、谱、距离与投影的重绘条件见[复核说明](audit/README.md)。训练、预检和不同方法的切换见[运行说明](docs/run.md)。

```sh
python audit/verify_validation.py
python audit/compare.py
python audit/test_comparison.py
python audit/verify_baselines.py
python audit/plot_probe.py
python audit/plot_resolution.py
python audit/plot_cka.py
```

独立实验保留在 `contributions/`，没有回填后发版本锁。GitHub Actions 中的统一包计数只统计 `inbox/`，查看实际进度请以[运行来源表](report/run-sources.md)及 [#13 的后续回复](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)为准。

## 先找编号，再看第一步

**可以直接协作。** 组内可自行调整技术路线，无需再问老师。编号代表主责，允许跨目录补位。已有结果按[独立成果](docs/submit.md#独立成果)先交，不必为了格式重跑。本轮先完成综述、实验报告和假设校验。

每人先把原论文的关键发现、证据位置和适用范围整理成 250～400 字，通过 PR 提交 `notes/XX.md`，05 从 main 取稿，XX 换成两位编号。**不用等综述写完才开始准备实验。** 首份 PR 即确认分工，调整可在 PR 或 Issue 说明，点击编号看任务卡和文件范围。

| 编号 | 现在可以开始 | 后续交接 |
|---|---|---|
| [01](tasks/01.md) | 定义可检验假设和判据，训练前留存 | 复核总表，写假设校验文档 |
| [05](tasks/05.md) | 先列综述大纲，整理 11 篇引文 | 统稿文献综述，给 01、11 提供文献依据 |
| [11](tasks/11.md) | 按 Step 4 列实验报告提纲，预留图表位置 | 整合五份解读，写全组唯一的实验报告 |
| [08](tasks/08.md) | 核实数据、权重，准备划分和加载接口 | 交 03，给 11 提供数据与模型说明 |
| [09](tasks/09.md) | 准备指标、分析和绘图模块 | 交 03，给 11 提供指标定义 |
| [03](tasks/03.md) | 先用小样例搭建训练和导出入口 | 合入 01、08、09 的交付，发布可运行工程与 README |
| [02](tasks/02.md) | 准备 CIFAR-100 × MAE | `cf_mae` 的四组结果和一段解读 |
| [07](tasks/07.md) | 准备 CIFAR-100 × SimCLR | `cf_simclr` 的四组结果和一段解读 |
| [06](tasks/06.md) | 准备 ImageNet-mini × MAE | `im_mae` 的四组结果和一段解读 |
| [04](tasks/04.md) | 准备 ImageNet-mini × SimCLR | `im_simclr` 的四组结果和一段解读 |
| [10](tasks/10.md) | 准备两套数据的随机初始化基线 | `random` 的两组结果和一段解读 |

## 怎么接起来

```mermaid
flowchart TD
  A["全员 · 每人通过 PR 提交文献短稿"] --> B["05 · 文献综述"]
  C["01 · 实验前保存假设与判据"] --> F["03 · 统一代码与运行说明"]
  D["08 · 数据和权重"] --> F
  E["09 · 指标与绘图"] --> F
  F --> G["02、07、06、04、10 · 五包并行，各发 PR"]
  G --> H["自动汇总 18 组结果"]
  H --> I["01 · 复核并逐条校验假设"]
  G --> J["11 · 全组一份实验报告"]
  H --> J
  B --> J
  I --> J
```

- 01 保留原始假设。03 维护统一工程和锁。已有结果可先交，单包准备好即可在本人授权下独立验证，无需等待其他四包。
- 选择统一汇总时，五个包各交一份结果文件、对应图表及 [100～200 字解读](docs/handoff.md)。五包合入 main 后，从成功的 Actions 运行下载 `experiment-summary`，或本地运行 `node merge.mjs`。01 与 11 共用这份总表。
- 用 [交接模板](docs/handoff.md) 核对谁写哪一段、引用哪张表。实验报告先独立成稿，若最后合交，可以直接作为综述后的实验部分。内部拆成四部分不代表指定了四个独立文件。

## 提交方式

从个人 fork 向本仓库 main 发 PR，标题用 `[编号] 交付内容`。同一阶段的补充推送到原分支。PR 已合并后，从最新 main 开新分支。检查通过后由维护者复核，显示 Merged 才算归档。公开提交会显示账号，只提交获准公开的脱敏内容。详见 [工作约定](AGENTS.md) 和 [进度汇总](https://github.com/Truman-min-show/ssl-representation-lab/actions/workflows/check.yml?query=branch%3Amain)。

可以把仓库链接和自己的编号交给常用开发助手。参考指令如下。

> 我是第 XX 号。先同步小组 main，读 AGENTS.md 和任务卡。先查 #13 最新记录、同包 PR 和分支，确认运行 ID 未重复。按已有授权直接推进，主动帮忙解决接口和依赖问题，技术选择由组内决定。优先复用现有成果，完成能做的部分再汇报。

## 03 · 训练与预检

**先看[运行说明](docs/run.md)。** 04、06、10 优先用 [04 千类子集](tools/im04/README.md)，不要重新划分。SimCLR 采用 Meta 发布的纯 SimCLR ViT-B/16。已有结果在 PR 里注明数据版本、实际配置、指标和证据。

用 `python train.py list` 查包和运行 ID，`python train.py verify-lock` 离线核对源码与[版本锁](lock.json)。真实输入用 `preflight` 检查。运行前看 [#13 最新交接](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)，确认整包均由自己执行。小组 main 已发布同一把锁时可用 `run` 生成统一汇总包。

已有 `trial` 保留原版本和目录，按[独立成果](docs/submit.md#独立成果)交付，无需补锁或重跑。恢复前确认原进程已停，同一目录一次只启动一个恢复进程。03 的[版本与证据核对](status/03.md#版本与报告对应关系)列出各包的实际设置和缺口，最新交接见[运行来源表](report/run-sources.md)和 [#13](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)。

## 本地命令

Node.js 22+ 和 Git 即可检查回收格式，无需安装训练依赖。

```sh
node check.mjs
node --test tests/aggregate.test.mjs
```

单包自查用 `node merge.mjs --only cf_mae`，换成自己的包名。五包完整时 `node merge.mjs` 可在本地重建 `summary/`。编号与运行 ID 以 [packets.json](packets.json) 为准。
