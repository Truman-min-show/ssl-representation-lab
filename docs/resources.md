# 共享资源索引

## 数据和权重

| 资源 | 入口 | 状态与注意事项 |
|---|---|---|
| CIFAR-100 | [作者主页](https://www.cs.toronto.edu/~kriz/cifar.html) | 由 08 生成划分脚本。应注明重划与官方划分差异 |
| ImageNet-mini | [ImageNet](https://www.image-net.org/) | 尚待确认有权使用的 1000 类子集和固定抽样方式。不能用同名百类子集代替 |
| MAE | [timm ViT-B/16](https://huggingface.co/timm/vit_base_patch16_224.mae) | 候选，待核验版本与整图特征实现 |
| SimCLR | [官方仓库](https://github.com/google-research/simclr) | 自然图像 ViT-B/16 候选见下文，尚未锁定 |

这里仅登记公开来源、检验方法与版本摘要。数据和模型由使用者遵守来源许可自行取得。权重或索引有疑问由 08 集中记录，避免多人重复下载和排查。

## 08 核验 SimCLR，03 确认后再锁定

- [Chen 等人的表 4](https://arxiv.org/pdf/2104.02057#page=6) 报告了 SimCLR ViT-B/16 在 ImageNet 上线性探测 73.9%。[该仓库公布的 ViT 模型](https://github.com/facebookresearch/moco-v3/blob/main/CONFIG.md#vit-models) 使用 MoCo v3，不能充当 SimCLR。论文数字不能当作小组实验结果。
- 可先核验 [SLIP 官方仓库 ViT-Base 表中 SimCLR 行](https://github.com/facebookresearch/SLIP#vit-base) 的 [simclr_base_25ep.pt](https://dl.fbaipublicfiles.com/slip/simclr_base_25ep.pt)。发布方标注 YFCC15M 自然图像、25 轮、ImageNet 线性评估 64.0%。[模型代码](https://github.com/facebookresearch/SLIP/blob/main/models.py) 中 `SIMCLR_VITB16` 对应 `vit_base_patch16_224`。避免误选同表的 SLIP、CLIP 或其他尺寸。链接已响应，文件内容、摘要、授权范围和加载结果仍待核验。
- **来源限制**　正式实验要求使用 Hugging Face 或 timm 的公开预训练检查点。上面的作者直链只作为核验线索。用 timm 创建网络再加载外部文件，不能证明权重本身由 timm 发布。08 需提供对应的模型卡与版本或 timm 权重标识，核对训练数据和模型许可。若只能取得作者直链，先在 GitHub 记录缺口，获得课程方明确认可后再考虑采用。在 `docs/sources.md` 记录来源、预训练目标与数据、预处理、版本及文件 SHA-256。验证骨干参数覆盖、分类头前 CLS 维度为 768、整图推理可重复。来源或适用性不清时在 GitHub Issue 留证据，03 暂不锁定。若与 MAE 的预训练数据不同，01 和 11 明示混杂因素，不能把差异全部归因于学习目标。

## 文献和交付

按[建议分工](../README.md)和[交接模板](handoff.md)整理材料。05 汇编至少 3000 字、引用全部 11 篇论文的文献综述。11 统写一份小组实验报告。01 保存假设并完成校验。03 负责可运行工程和 README。本轮暂不做课堂展示。全部文件按 [GitHub 提交步骤](github.md) 交付。受限材料保留本地。

## 冻结前检查

- 01 把训练前的判据写入 hypotheses.md。08 和 09 分别提交数据模型入口及分析模块，同时提交 docs/sources.md 和 docs/metrics.md，03 整合训练和小样例。
- 03 在 docs/run.md 列出依赖、数据获取步骤、预检、按包运行、续跑、导出命令及冻结的源提交号。用锁定的归档文件和配置生成摘要，记录摘要计算对象，避免把 lock.json 自己计入归档。
- 03 提交 lock.json 后才允许正式实验。对训练、分析、划分、权重的修订必须重新生成对应摘要，并评估已收包是否需要重做。无需变更其他同学的数据文件。

[GitHub Fork 与 PR 指南](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project) · [提交邮箱说明](https://docs.github.com/en/account-and-profile/reference/email-addresses-reference) · [首次贡献者的工作流审批](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks)
