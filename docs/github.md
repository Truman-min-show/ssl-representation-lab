# GitHub 提交步骤

**全部协作记录和可交付文件留在本仓库。** 微信群只转发入口和提醒。无需在群里报到、重复发文件或晒提交截图。分工是建议，可以调整。

## 只用两个入口

- [Issues](https://github.com/Truman-min-show/ssl-representation-lab/issues) 记录想换的任务、依赖、需要大家确认的问题和决定。先查已有讨论，同一件事在原帖更新。标题如 `[08] SimCLR 权重来源待核`，正文写证据、受影响编号和需要谁确认。接受当前分工的同学首份 PR 即确认，暂时无文件也可先开 Issue。普通工作无需每天报进度。计算状态变更请及时更新 #13。
- [Pull Requests](https://github.com/Truman-min-show/ssl-representation-lab/pulls) 提交或修订文件。评审意见和进度直接写在这份 PR 下。有相关 Issue 时附上编号。评论或附件不能替代入库文件。没有 PR 时，可先用 Issue 说明卡点。

## 实验协调

[Issue #13](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735) 是全组计算交接记录，PR 负责交付，分支用于开发。01 可以代跑、复核数据、测速或协助补算。**先查本帖近期回复与相关 PR，按 [packets.json](../packets.json) 的运行 ID 协调**，不要只看表头或有没有提交。01 本机在线时每 30 分钟检查 PR、分支、Issue 和已接手的实验。开跑前仍需刷新本帖。已在同一流程排队的任务也由原执行者占用。

1. 主责在 #13 追加一条记录，写清编号、运行 ID、执行者、状态、划分摘要或版本、训练设置、预计更新时间。已跑的直接登记结果，未知不等于未开始。预检和测速单独标明，不占用训练任务。如已有 PR，可贴链接避免重复写说明。
2. 开始计算前，先发准备开跑记录并刷新。已有相同 ID 在跑、完成或被认领时，后发者暂停启动，在原帖核对。不同参数的补充实验单独写清目的和标识。整包命令会启动包内全部运行，`random` 覆盖两套数据；有任一行已跑或已交接时，不能直接再启整包。恢复时使用原代码版本、环境、参数和私有目录，先确认原进程已停止，再使用 `--resume`。新增测试也会改变工程归档摘要，已在跑的目录不要直接同步新版。
3. 需要帮忙时，原执行者先明确「未启动或已停、交给谁、涉及哪些 ID、现有产物、从哪里接续」。接手者确认输入、配置和本人算力授权后在 #13 回复，再开始执行。原执行者不再启动该范围。未回复不自动释放，不终止别人的进程。完成、中断、撤销或返还时追加记录。
4. 交接计算不改变主责。执行者交脱敏结果和证据，主责可在本人 PR 提交复核、分析和图表，互链已有提交。多人分跑时逐行记录实际执行者，不把多人结果写成单人生成的统一包。先用独立成果通道，避免反复提交同一份数据。
5. 修改共享代码先查最近提交、分支和 PR，并在 #13 或相关 PR 说明文件范围，优先在原作者的工作上补测试或适配。只修改自己的分支，协调同一文件的并发改动。不要覆盖他人进行中的工作。

示例（仅示范格式，不是认领记录）

```text
06 ｜ im_mae 四行 ｜ 未启动，请 01 接手整包 ｜ im04，MAE，按 03 配置 ｜ 06 保留结果核对和解读
01 ｜ 确认接手 im_mae 四行 ｜ 输入已核对 ｜ 预计今晚更新 ｜ 06 不再启动
01 ｜ im_mae 四行完成 ｜ 见结果 PR ｜ 06 请复核，11 可引用
```

## 第一次提交

1. 点 [任务卡](../tasks)，找到自己的两位编号。登录 GitHub，检查公开显示名、提交邮箱及文件元数据。只提交本人获准公开的脱敏内容。
2. [Fork 仓库](https://github.com/Truman-min-show/ssl-representation-lab/fork)，从最新上游 main 新建分支，如 `task/02-notes`。只交文字时可在自己的分支用 **Add file → Create new file**，输入 `notes/02.md`，按[短稿模板](handoff.md)填写并保存提交。替换成自己的编号。
3. 在个人仓库选 **Contribute → Open pull request**，目标选 `Truman-min-show/ssl-representation-lab` 的 `main`。标题如 `[02] MAE 文献短稿`，按模板列出文件、检查结果和待确认项。核对 Files changed 后创建 PR。只推送个人仓库还没有交到小组。
4. 在 [PR 列表](https://github.com/Truman-min-show/ssl-representation-lab/pulls) 能找到自己的记录就算已提交。首次贡献的自动检查可能等待维护者批准。需要修改时向同一分支继续提交，原 PR 会更新。通过检查并由维护者复核合并后显示 **Merged**，接收方从 main 取用。下一阶段同步上游后再开新分支、新 PR。

## 文件放哪里

下表为主责建议。协作工具、跨目录修复和阶段稿在 PR 说明用途即可。已跑实验按[独立成果](submit.md#独立成果)先提交，自动汇总包再按表中约定交接。

| 编号 | 入库文件 | 使用者 |
|---|---|---|
| 全员 | `notes/XX.md`，文献短稿 250～400 字 | 05 |
| 01 | 实验前 `hypotheses.md`，实验后 `audit/validation.md` | 03、11 |
| 08、09 | 任务卡指定代码和测试，分别附 `docs/sources.md`、`docs/metrics.md` | 03、11 |
| 03 | 训练工程、README、`docs/run.md`、`lock.json` | 全员 |
| 02、04、06、07、10 | 独立成果用 `contributions/XX/` 或 `status/XX.md`。统一包每包一份 PR，同时含 `inbox/包名.json`、`evidence/包名/` 和 `findings/XX.md`（100～200 字） | 01、11 |
| 05、11 | 分别交 `review/literature.md`、`report/experiment.md` | 全组 |

例如 02 的统一包 PR 同时包含 `inbox/cf_mae.json`、`evidence/cf_mae/` 和 `findings/02.md`。包名及解读编号按 [packets.json](../packets.json) 的任务编号，实际执行者在 JSON 的 operator 中如实填写。约定调整后在 Issue 记录，涉及包归属变化先同步任务卡和配置。

## 怎么确认收齐了

看 [main 最新成功检查](https://github.com/Truman-min-show/ssl-representation-lab/actions/workflows/check.yml?query=branch%3Amain+event%3Apush) 的 Summary，核对缺交短稿编号、五个实验包和主要文档。PR 页的检查只反映该分支。独立成果另查 `contributions/`、`status/` 和 #13，不能凭统一包数量判断是否开跑。汇总工具不评判内容质量。五包齐备后，主分支成功运行的 Artifacts 中提供 `experiment-summary`。

**公开范围**　Issues、评论、分支、提交记录和 PR 都可被查看。不要上传姓名表、指导书、原文 PDF、原始数据、权重、完整日志或凭据。受限材料不属于公开交付物，只登记允许公开的来源、版本与摘要。无法公开时先停在本地，通过 GitHub 仅说明缺口，不在群里补交。
