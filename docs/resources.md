# 共享资源索引

## 数据和权重

| 资源 | 入口 | 状态与注意事项 |
|---|---|---|
| CIFAR-100 | [作者主页](https://www.cs.toronto.edu/~kriz/cifar.html) | 由 08 生成划分脚本。应注明重划与官方划分差异 |
| ImageNet-mini | [ImageNet](https://www.image-net.org/) | 尚待确认有权使用的 1000 类子集和固定抽样方式。不能用同名百类子集代替 |
| MAE | [timm ViT-B/16](https://huggingface.co/timm/vit_base_patch16_224.mae) | 候选，待核验版本与整图特征实现 |
| SimCLR | [官方仓库](https://github.com/google-research/simclr) | 待确认自然图像 ViT-B/16 检查点。ResNet 不能直接用于本对照 |

这里仅登记公开来源、检验方法与版本摘要。数据和模型由使用者遵守来源许可自行取得。权重或索引有疑问由 08 集中记录，避免多人重复下载和排查。

## 文献和交付

按[建议分工](../README.md)和[交接模板](handoff.md)整理材料。05 汇编至少 3000 字、引用全部 11 篇论文的文献综述。11 统写一份小组实验报告。01 保存假设并完成校验。03 负责可运行工程和 README。本轮暂不做课堂展示。未授权公开的材料仅在组内交接。

## 冻结前检查

- 01 把训练前的判据写入 hypotheses.md。08 和 09 分别提交数据模型入口及分析模块，03 整合训练和小样例。
- 03 在 docs/run.md 列出依赖、数据获取步骤、预检、按包运行、续跑、导出命令及冻结的源提交号。用锁定的归档文件和配置生成摘要，记录摘要计算对象，避免把 lock.json 自己计入归档。
- 03 提交 lock.json 后才允许正式实验。对训练、分析、划分、权重的修订必须重新生成对应摘要，并评估已收包是否需要重做。无需变更其他同学的数据文件。

[GitHub Fork 与 PR 指南](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project) · [提交邮箱说明](https://docs.github.com/en/account-and-profile/reference/email-addresses-reference) · [首次贡献者的工作流审批](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks)
