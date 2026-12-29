# 交接与自动汇总

在仓库根目录使用 Node.js 22 或更高版本，无第三方依赖。主分支和 PR 分别运行检查，训练由组员在各自获准的设备上执行。

所有文件按 [GitHub 提交步骤](github.md) 通过 PR 提交。进度、讨论与变更在对应 PR 或 Issue 中记录。

## 独立成果

已跑完的实验、部分结果、可复用工具和分析都可以先交，不必等全组锁。用 `status/XX.md` 写结论与缺口，或放在 `contributions/XX/`（XX 为主责编号）。可直接提交脱敏的 Markdown、CSV、JSON 和小图，保留作者与执行者。单包试跑的 `review/` 中只选可公开的文件，检查元数据。图表限每张 5 MiB 以内的 `tsne.png`、`umap.png`、`curve.png`、`spectrum.png`、`stats.png`、`head_spectrum.png`。可按运行 ID 建子目录，如 `contributions/04/im_simclr_r8/curve.png`，目录名只用英文字母、数字、下划线和短横线。禁止上传图片样本、私有索引、原始预测、权重和完整日志。

- 写清数据版本、划分摘要或可复核的分片和抽样版本、样本数、权重来源、评估集和指标定义。缺什么就写明什么。
- 记录实际轮数、学习率、有效批量、LoRA 注入位置、秩、缩放和精度。优先保留曲线、结果表、关键图和运行编号。
- 01、11 先按样本和测量口径核对。有一致证据的直接进入报告，差异会影响解释的分列并标注。优先利用本地特征和预测补算。不同划分、不同评估集不能伪装成同一对照，不能给已有结果套上后来发布的锁。
- 独立成果不参与 `merge.mjs` 的五包自动合表。不得为通过检查补造指标或缺失行。

## 统一汇总包的冻结和回传

1. 03 复制 lock.example.json 为 lock.json。release_sha256 填正式工程的归档摘要，formula_sha256 填冻结配置与分析口径文件摘要，weights 填两个权重文件的摘要，datasets 填样本划分索引摘要与实际验证样本数。摘要为小写 64 位 SHA-256。不同设备先核实各自使用的文件，不能只复制摘要。示例中的 null 不代表真实值。
2. 03 的导出器依照 packet.example.json 生成 inbox/<包名>.json，每组只交一份 JSON。packet 取 packets.json 的键，operator 只填实际执行人的两位分工编号（01 至 11），lock 嵌入实际核对后的完整锁。runs 的 id 只能取本包指定编号。n_val 是实际验证样本数。每行必须包含模板中的全部指标键，未适用字段为 null。每项按实验协议计算，不能用零替代缺失。
3. 每行 evidence 为相对路径数组，文件放 evidence/<包名>/<运行编号>/。交小文件 stats.csv（含范数、类内外距离统计）、spectrum.csv（完整能量谱）、tsne.png、umap.png、run.json（配置、日志摘要、耗时、显存及复现命令）。训练组另交 curve.csv（epoch、train_top1、val_top1），LP 另交 head_spectrum.csv。retained 填可追溯归档编号（只用字母数字、连字符、点和下划线）。勿含口令、令牌、绝对私有路径或无权分发的内容。
4. 在同一份 PR 提交自己的 inbox 文件、对应 evidence 目录和 findings/XX.md。同一 PR 内更新可公开的个人短稿与进度。不要推送原始日志、设备名和本地路径。

## 命令

- 渐进检查 `node check.mjs`。允许其他包暂未交。有任何正式包时必须有锁文件，五包齐备时自动合表。

- 单包自查（示例） `node merge.mjs --only cf_mae`
- 合表 `node merge.mjs`

缺包、重复运行、锁不符、缺指标、数值越界、样本数或证据文件不符会写入 summary/check.txt 并返回非零状态。校验失败会在 summary/table.csv 只保留表头、清空派生比较表，避免误用旧结果。通过后写出含内外距离比和余弦漂移的 table.csv、四组 r16 与 r8 漂移差 rank.csv，以及带实际执行人的 check.txt。单包自查只打印到控制台。每次运行前须确保 inbox 只有最终版本，重复提交请先移出旧版。

工具检查结构、声明的版本一致性、证据文件存在性和部分数值关系。不会证明文件内的真实来源，不能代替核对日志、手算样例与图表。完整交付还要检查 05 的综述、11 的实验报告、01 的假设校验和 03 的工程与 README。每包附一份 [100～200 字结果解读](handoff.md)，存入 findings/XX.md，11 从 main 读取。
