# 自监督视觉表征实验室

在同一批图像上比较 SimCLR 和 MAE，检验线性探针与两种秩的 LoRA 如何影响分类表现和表征几何。

[检查与汇总](../../actions/workflows/check.yml) · [待合并任务](../../pulls) · [实验协议](docs/protocol.md) · [数据和权重](docs/resources.md) · [交接格式](docs/submit.md)

**项目协作统一在 GitHub。** [Issues](https://github.com/Truman-min-show/ssl-representation-lab/issues) 记录分工确认、调整、问题与决定，[Pull Requests](https://github.com/Truman-min-show/ssl-representation-lab/pulls) 提交所有文件并跟进修改。微信群只发入口和提醒，不收作业、进度或截图。先读 [提交步骤](docs/github.md)，再点下方编号。

## 先找编号，再看第一步

**这是建议分工，可协商调整。** 本轮暂不准备 PPT 和课堂汇报。全组共写一份实验报告，每个实验包只交一次数据、图表和一段解读。文献综述、实验报告、假设校验先分开写，提交时按要求组合。

每人先把原论文的关键发现、证据位置和适用范围整理成 250～400 字，通过 PR 提交 `notes/XX.md`，05 从 main 取稿，XX 换成两位编号。**不用等综述写完才开始准备实验。** 首份 PR 即确认分工，需调整先开 Issue，点击编号看任务卡和文件范围。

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

- 01 在看到正式结果前提交 `hypotheses.md`。03 核对后在主分支发布 `lock.json` 和 `docs/run.md`。实验负责人先准备文献、核对输入，等统一版本和预检通过后再按本人授权运行。
- 五个包各交一份结果文件、对应图表及 [100～200 字解读](docs/handoff.md)。五包合入 main 后，从成功的 Actions 运行下载 `experiment-summary`，或本地运行 `node merge.mjs`。01 与 11 共用这份总表。
- 用 [交接模板](docs/handoff.md) 核对谁写哪一段、引用哪张表。实验报告先独立成稿，若最后合交，可以直接作为综述后的实验部分。内部拆成四部分不代表指定了四个独立文件。

## 提交方式

从个人 fork 向本仓库 main 发 PR，标题用 `[编号] 交付内容`。同一阶段的补充推送到原分支。PR 已合并后，从最新 main 开新分支。检查通过后由维护者复核，显示 Merged 才算归档。公开提交会显示账号，只提交获准公开的脱敏内容。详见 [工作约定](AGENTS.md) 和 [进度汇总](https://github.com/Truman-min-show/ssl-representation-lab/actions/workflows/check.yml?query=branch%3Amain)。

可以把仓库链接和自己的编号交给常用开发助手。参考指令如下。

> 我是第 XX 号，请先读 main 分支的 AGENTS.md、docs/github.md、我的任务卡和 docs/handoff.md。核对已有进展，完成可以独立开展的工作并自检。对外提交和正式训练等我授权。最后只列出已交付文件和仍缺的输入。

## 03 · 训练与预检

**当前可做设备和接口预检，尚未开放正式训练。** 先按[运行说明](docs/run.md)安装环境。用 `python train.py list` 查包名，`python train.py smoke --packet-id cf_mae` 用合成小样例测试端到端流程，`python train.py device --device cuda` 检查完整 ViT-B/16 的梯度与冻结状态。预检不会提交实验结果。

待 [#13](https://github.com/Truman-min-show/ssl-representation-lab/issues/13) 的数据和权重来源、[CIFAR 划分复核](status/03.md)落实，且主分支发布 `lock.json` 后，按[五包命令表](docs/run.md#按包运行)切换实验。训练、续跑、末轮测试、分析和导出均经 `train.py`。只运行自己获准的包。

## 本地命令

Node.js 22+ 和 Git 即可检查回收格式，无需安装训练依赖。

```sh
node check.mjs
node --test tests/aggregate.test.mjs
```

单包自查用 `node merge.mjs --only cf_mae`，换成自己的包名。五包完整时 `node merge.mjs` 可在本地重建 `summary/`。编号与运行 ID 以 [packets.json](packets.json) 为准。
