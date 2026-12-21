# 自监督视觉表征实验室

在同一批图像上比较 SimCLR 和 MAE，检验线性探针与两种秩的 LoRA 如何影响分类表现和表征几何。

[检查与汇总](../../actions/workflows/check.yml) · [待合并任务](../../pulls) · [实验协议](docs/protocol.md) · [数据和权重](docs/resources.md) · [交接格式](docs/submit.md)

## 只需告诉 Codex 你的编号

> 我是第 XX 号。请读取 https://github.com/Truman-min-show/ssl-representation-lab 的 main 分支、AGENTS.md 和 tasks/XX.md，按任务卡执行。先检查是否已有本编号的 PR，复用我自己的分支。授权你用我的 GitHub 账号在个人 fork 上提交本任务可公开、已脱敏且经过检查的文件，向原仓库发起或更新 PR。遇到依赖，先完成独立部分，最后只列需要我决定的事项。不要自行启用付费资源或启动正式训练。

将两处 XX 替换为同一编号。若不想公开 GitHub 账号，删去发布授权，只在本地完成，私下交接脱敏文件。公开 PR、提交记录和 fork 会显示参与者的账号。**姓名对应表只在组内保存。**

## 谁先开始

先按原文献主题分工。没有设备的成员可在组内交换整包；提交时保留任务编号，用编号记录实际执行者。点击编号查看任务和文件范围。

| 编号 | 负责事项 | 交给谁 |
|---|---|---|
| [03](tasks/03.md) | 整合训练和提取程序，发布预检、运行命令与版本锁 | 五个实验包 |
| [08](tasks/08.md) | 确认数据、权重来源和划分脚本 | 03 |
| [09](tasks/09.md) | 统一指标、分析与绘图脚本 | 03 |
| [05](tasks/05.md) | 先提交假设和判据，最后统稿与校验假设 | 03、最终报告 |
| [02](tasks/02.md) | CIFAR-100 × MAE · `cf_mae` | 4 组结果 |
| [07](tasks/07.md) | CIFAR-100 × SimCLR · `cf_simclr` | 4 组结果 |
| [06](tasks/06.md) | ImageNet-mini × MAE · `im_mae` | 4 组结果 |
| [04](tasks/04.md) | ImageNet-mini × SimCLR · `im_simclr` | 4 组结果 |
| [10](tasks/10.md) | 两个数据集的随机初始化全参监督基线 · `random` | 2 组结果 |
| [11](tasks/11.md) | 整理文献索引、准备汇报大纲与讲稿 | 最终展示 |
| [01](tasks/01.md) | 复核结果、解释边界和四项交付 | 05、11 |

所有人可并行准备 `notes/XX.md`。正式训练需先确认主分支已发布 `lock.json` 和 `docs/run.md`，通过预检并取得本人设备授权。缺少这些文件时先准备文献、设备和输入检查。禁止代填实验结果。原始资料、训练数据和权重留在各自授权环境。

## 如何协作

1. 从 main 开始，在自己的 fork 开任务分支。PR 标题用 `[编号] 简短交付内容`。默认不必添加协作者、开额外 Issue 或维护共享进度表。后续改动推回同一分支。状态只写自己的 `status/XX.md`。
2. 第一批先合并 05 的假设、08 的入口和 09 的分析，03 再集成并冻结。实验包各自复用本地特征，提交一份小型 JSON 和配套的统计、曲线、图表。首次 fork 的自动检查可能需要维护者批准。
3. PR 检查允许分批提交。五包合入 main 后，成功的 Actions 运行提供 `experiment-summary` 下载，含 18 行结果、4 组秩差和检查记录。01 复核后交 05 和 11。通过检查只表示数据结构和声明符合要求，仍需核对证据。
4. GitHub 不会自动唤醒个人 Codex。依赖就绪后可以在原对话发“同步上游并继续本卡”。正式训练需另附“允许正式训练”和本机可用资源范围。

## 本地命令

Node.js 22+ 和 Git 即可检查回收格式，不用安装额外依赖。训练工程由 03 负责整合。

```sh
node check.mjs
node --test tests/aggregate.test.mjs
```

单包自查用 `node merge.mjs --only cf_mae`，换成自己的包名。五包完整时 `node merge.mjs` 可在本地重建 `summary/`。编号与运行 ID 以 [packets.json](packets.json) 为准。
