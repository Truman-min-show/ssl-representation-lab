# 共享资源索引

## 数据和权重

| 资源 | 入口 | 状态与注意事项 |
|---|---|---|
| CIFAR-100 | [作者主页](https://www.cs.toronto.edu/~kriz/cifar.html) | 由 08 生成划分脚本。应注明重划与官方划分差异 |
| ImageNet-mini | [04 千类数据方案](../tools/im04/README.md) | 优先验证原 80/10/10 划分。需有使用权，不混用百类版或其他划分 |
| MAE | [timm ViT-B/16](https://huggingface.co/timm/vit_base_patch16_224.mae) | 已登记摘要，整图无随机遮挡，核对 CLS |
| SimCLR | [Meta 发布表](https://github.com/facebookresearch/SLIP#vit-base) | 使用 SimCLR ViT-B/16 行，排除 SLIP 联合模型 |

这里仅登记公开来源、检验方法与版本摘要。数据和模型由使用者遵守来源许可自行取得。权重或索引有疑问由 08 集中记录，避免多人重复下载和排查。

## 08 核验 SimCLR，03 确认后再锁定

- [Chen 等人的表 4](https://arxiv.org/pdf/2104.02057#page=6) 报告了 SimCLR ViT-B/16 在 ImageNet 上线性探测 73.9%。[该仓库公布的 ViT 模型](https://github.com/facebookresearch/moco-v3/blob/main/CONFIG.md#vit-models) 使用 MoCo v3，不能充当 SimCLR。论文数字不能当作小组实验结果。
- [Meta 发布的纯 SimCLR 检查点](https://dl.fbaipublicfiles.com/slip/simclr_base_25ep.pt) 使用 YFCC15M、25 轮。[模型代码](https://github.com/facebookresearch/SLIP/blob/main/models.py) 中的 SIMCLR_VITB16 对应 vit_base_patch16_224。核对方法和 SHA-256 见[来源说明](sources.md)。
- 记录实际发布者、模型目标、预处理、版本与使用条件，可用原作者直链。08 核对权重与整图 CLS，03 复验。01、11 写清预训练数据和训练配方的差异。

## 文献和交付

按[建议分工](../README.md)和[交接模板](handoff.md)整理材料。05 汇编至少 3000 字、引用全部 11 篇论文的文献综述。11 统写一份小组实验报告。01 保存假设并完成校验。03 负责可运行工程和 README。本轮暂不做课堂展示。全部文件按 [GitHub 提交步骤](github.md) 交付。受限材料保留本地。

## 冻结前检查

- 01 把训练前的判据写入 hypotheses.md。08 和 09 分别提交数据模型入口及分析模块，同时提交 docs/sources.md 和 docs/metrics.md，03 整合训练和小样例。
- 03 在 docs/run.md 列出依赖、数据获取步骤、预检、按包运行、续跑、导出命令及冻结的源提交号。用锁定的归档文件和配置生成摘要，记录摘要计算对象，避免把 lock.json 自己计入归档。
- 统一汇总包使用 03 发布的锁，变更时重新核对受影响的行。独立实验只需核验实际使用的资源并记录版本，按[独立成果](submit.md#独立成果)交接。

[GitHub Fork 与 PR 指南](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project) · [提交邮箱说明](https://docs.github.com/en/account-and-profile/reference/email-addresses-reference) · [首次贡献者的工作流审批](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks)
