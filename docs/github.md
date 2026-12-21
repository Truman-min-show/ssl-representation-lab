# GitHub 提交步骤

**全部协作记录和可交付文件留在本仓库。** 微信群只转发入口和提醒。无需在群里报到、重复发文件或晒提交截图。分工是建议，可以调整。

## 只用两个入口

- [Issues](https://github.com/Truman-min-show/ssl-representation-lab/issues) 记录想换的任务、依赖、需要大家确认的问题和决定。先查已有讨论，同一件事在原帖更新。标题如 `[08] SimCLR 权重来源待核`，正文写证据、受影响编号和需要谁确认。接受当前分工的同学首份 PR 即确认，暂时无文件也可先开 Issue。无需每天报进度。
- [Pull Requests](https://github.com/Truman-min-show/ssl-representation-lab/pulls) 提交或修订文件。评审意见和进度直接写在这份 PR 下。有相关 Issue 时附上编号。评论或附件不能替代入库文件。没有 PR 时，可先用 Issue 说明卡点。

## 第一次提交

1. 点 [任务卡](../tasks)，找到自己的两位编号。登录 GitHub，检查公开显示名、提交邮箱及文件元数据。只提交本人获准公开的脱敏内容。
2. [Fork 仓库](https://github.com/Truman-min-show/ssl-representation-lab/fork)，从最新上游 main 新建分支，如 `task/02-notes`。只交文字时可在自己的分支用 **Add file → Create new file**，输入 `notes/02.md`，按[短稿模板](handoff.md)填写并保存提交。替换成自己的编号。
3. 在个人仓库选 **Contribute → Open pull request**，目标选 `Truman-min-show/ssl-representation-lab` 的 `main`。标题如 `[02] MAE 文献短稿`，按模板列出文件、检查结果和待确认项。核对 Files changed 后创建 PR。只推送个人仓库还没有交到小组。
4. 在 [PR 列表](https://github.com/Truman-min-show/ssl-representation-lab/pulls) 能找到自己的记录就算已提交。首次贡献的自动检查可能等待维护者批准。需要修改时向同一分支继续提交，原 PR 会更新。通过检查并由维护者复核合并后显示 **Merged**，接收方从 main 取用。下一阶段同步上游后再开新分支、新 PR。

## 文件放哪里

| 编号 | 入库文件 | 使用者 |
|---|---|---|
| 全员 | `notes/XX.md`，文献短稿 250～400 字 | 05 |
| 01 | 实验前 `hypotheses.md`，实验后 `audit/validation.md` | 03、11 |
| 08、09 | 任务卡指定代码和测试，分别附 `docs/sources.md`、`docs/metrics.md` | 03、11 |
| 03 | 训练工程、README、`docs/run.md`、`lock.json` | 全员 |
| 02、04、06、07、10 | 每包一份 PR，同时含 `inbox/包名.json`、`evidence/包名/` 和 `findings/XX.md`（100～200 字） | 01、11 |
| 05、11 | 分别交 `review/literature.md`、`report/experiment.md` | 全组 |

例如 02 的实验 PR 同时包含 `inbox/cf_mae.json`、`evidence/cf_mae/` 和 `findings/02.md`。包名及解读编号按 [packets.json](../packets.json) 的任务编号，实际执行者在 JSON 的 operator 中如实填写。约定调整后在 Issue 记录，涉及包归属变化先同步任务卡和配置。

## 怎么确认收齐了

看 [main 最新成功检查](https://github.com/Truman-min-show/ssl-representation-lab/actions/workflows/check.yml?query=branch%3Amain+event%3Apush) 的 Summary，核对缺交短稿编号、五个实验包和主要文档。PR 页的检查只反映该分支。汇总工具不评判内容质量。五包齐备后，主分支成功运行的 Artifacts 中提供 `experiment-summary`。

**公开范围**　Issues、评论、分支、提交记录和 PR 都可被查看。不要上传姓名表、指导书、原文 PDF、原始数据、权重、完整日志或凭据。受限材料不属于公开交付物，只登记允许公开的来源、版本与摘要。无法公开时先停在本地，通过 GitHub 仅说明缺口，不在群里补交。
