# 03 · 统一训练、提取和交接

**按包推进。** 请先看[协调表和最新回复](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735)。已有实验直接按[独立成果](submit.md#独立成果)提交。仅检查环境和输入用 `preflight`。新实验按本人授权用 `trial`，无需等全组锁。`run` 和 `export` 专供发布统一锁后的汇总包。

## 先跑小样例

使用 V100 兼容环境时，跳到下方的「V100 兼容安装」，跳过默认安装和 `smoke`。

在仓库根目录使用 Git、Node.js 22+ 和 64 位 Python 3.11。Windows 可用 `py -3.11 -m venv .venv`，在 PowerShell 执行 `.\.venv\Scripts\Activate.ps1`。Linux 可用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate`。以下命令在激活的环境内运行。

```sh
python train.py list
python -m pip install -r requirements.txt
python -m pip check
python train.py smoke --packet-id cf_mae
```

需要 NVIDIA GPU 时，先按[PyTorch 安装表](https://pytorch.org/get-started/previous-versions/)装匹配驱动的 torch 2.10.0 与 torchvision 0.25.0，再装上述 requirements。例如支持 CUDA 12.8 的环境用 `python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128`。仅用 CPU 可提前安装同版本的 `--index-url https://download.pytorch.org/whl/cpu` 构建。训练只用一张卡，按本机环境选择可见设备。默认 `--device cpu`，需要 GPU 的命令请显式加 `--device cuda`。

| 命令 | 通过意味着什么 |
|---|---|
| `python train.py list` | 按 [packets.json](../packets.json) 核对 5 包 18 行，打印编号、顺序与未核实资源。只需标准库。 |
| `python train.py smoke` | 32×32 合成输入、单层小型 ViT、768 维 CLS，每个训练设置只跑 1 轮。用真实优化、09 的分析与绘图、Node 单包和五包汇总检查 18 行与 4 个秩差。加 `--packet-id` 时只检查一包。临时文件自动清理。 |
| `python train.py device --device cuda` | 用随机初始化的完整 ViT-B/16、两张合成图验证 224×224 前向、重复推理、LP、两秩 LoRA 和全参更新。训练模式各走一个优化步，不访问真实数据。 |
| `python train.py preflight --packet-id cf_mae --device cuda` | 重新扫描真实输入和索引，用 08 加载候选骨干，检查整图与两视图、首批验证 CLS、初始 LoRA 恒等性与参数数目。在本地私有目录临时导出首批 NPZ，用 09 的读取器核对 ID、标签与全部向量后清理。没有优化步骤，不产生正式指标。 |

第一次 UMAP 会编译数值内核。单个小批次成功不能保证长时间训练的显存、磁盘和总耗时满足要求。默认 `--workers 0`，尤其在 Windows 上可避免多个进程复制整份 CIFAR 缓冲区。CPU 线程过多时可在启动前限制 OMP、MKL 和 OpenBLAS 线程数。

### V100 兼容安装

仅 `preflight` 和 `trial` 额外接受以下 CUDA 11.8 组合。Linux 下在仓库根目录新建独立环境，保留其余依赖的固定版本。

```sh
python3.11 -m venv private/v100-env
. private/v100-env/bin/activate
python -m pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
sed -E '/^torch(vision)?==/d' requirements.txt > private/v100-env/requirements-v100.txt
python -m pip install -r private/v100-env/requirements-v100.txt
python -m pip check
python -c "from training.protocol import versions; versions(allow_compat=True)"
```

准备好材料后，先按「单包独立实验」中的命令检查真实输入。独立实验的 `review/summary.json` 会记录实际软件版本。统一发布、`run` 和 `export` 仍使用默认环境。

## 准备本地材料

以 [08 的来源说明](sources.md) 为准。`private/` 只放在本机，禁止上传。使用其他磁盘时给预检、运行和导出传相同的 `--private` 目录，其中仍按下列名称组织资源。08 的索引生成命令默认写入仓库的 `private/`，换盘时一并保存原始索引，勿用文本编辑器重排。

| 需要的包 | 本地准备与核对 |
|---|---|
| `cf_mae`、`cf_simclr`、`random` | 从 [CIFAR 官方页](https://www.cs.toronto.edu/~kriz/cifar.html) 取 CIFAR-100 binary 为 `private/cf.tar.gz`。重新运行 `python assets.py cf private/cf.tar.gz` 和 `python train.py audit-cf`。核对新版摘要，不要混用旧索引。 |
| `im_mae`、`im_simclr`、`random` | 按 [04 说明](../tools/im04/README.md) 在有使用权的环境复现，已有三件套可直接复核。执行 `python assets.py im private/im04/imagenet-mini` 生成统一格式的 `private/im.json`，保留原划分。 |
| `cf_mae`、`im_mae` | 将 [timm/vit_base_patch16_224.mae 固定版本](https://huggingface.co/timm/vit_base_patch16_224.mae/blob/9085cfddecbe125d73b95d25b7d4eb4832f216fa/model.safetensors) 的编码器存为 `private/mae.safetensors`，遵守模型卡使用条件。 |
| `cf_simclr`、`im_simclr` | 将 [Meta 纯 SimCLR 文件](https://dl.fbaipublicfiles.com/slip/simclr_base_25ep.pt) 存为 `private/simclr_base_25ep.pt`。加载器按固定摘要、模型标记和参数严格匹配。 |
| `random` | 需要两份数据，无需下载预训练权重。从随机状态开始监督训练。 |

按 [#15 的评审意见](https://github.com/Truman-min-show/ssl-representation-lab/pull/15#issuecomment-8161053681)，02、07、10 请勿各自调整划分。08、03 在同版代码上分别从原始压缩包重建索引，比较 `audit-cf` 输出。须有 60,000 个不同 ID、100 类，`per_class` 的训练、验证、测试数依次为 480、60、60。`pixels.across` 和 `train_only_feasibility.same_label_exchanges` 都应为 0，前者检查跨集重复，后者检查是否仍有重复组成员留在验证集或测试集。01 已在两个环境重建相同索引。08、03 复核时直接对照 `config/sources.json` 标注的摘要。只在 GitHub 记录摘要和计数。

## 单包独立实验

先查 [#13 的最新回复](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)，按[交接步骤](github.md#实验协调)登记并刷新。若包内已有运行请勿直接启动整包。下面以 02 为例。下方第一条命令仅作输入检查。其他包替换包名和实际执行编号。正在运行时不要切分支或修改配置。

```sh
python train.py preflight --packet-id cf_mae --device cuda
```

**以下命令会启动真实训练。** 确认本包全部运行 ID 均由自己执行且本人已授权后再使用。

```sh
python train.py trial --packet-id cf_mae --operator 02 --device cuda
```

`trial` 不需要 Node 或全组锁。只核对本包所需的索引与权重，使用与统一入口相同的训练、测试和分析模块。中断后使用同一版本、环境、目录和命令加 `--resume`。检查 `private/runs/<摘要前16位>/<包>/review/summary.json` 与其下的 `evidence/`，将允许公开的摘要和证据整理到 `contributions/XX/`。独立结果不能直接放入 inbox。已用其他实现完成的无需为了生成此目录重新训练。

## 按包运行

**仅在主分支有正式锁且获得运行授权后使用。** 从小组仓库克隆时先 `git fetch origin main`。从个人 fork 克隆时，首次用 `git remote add upstream https://github.com/Truman-min-show/ssl-representation-lab.git`，再 `git fetch upstream main`。从该小组 main 的最新提交新建个人任务分支。脚本离线核对本地的上游跟踪分支，不会代替你联网获取最新版本。

| 负责人 | 一条命令跑完整包 | 运行顺序 |
|---|---|---|
| 02 | `python train.py run --packet-id cf_mae --operator 02 --device cuda` | raw、LP、r8、r16 |
| 04 | `python train.py run --packet-id im_simclr --operator 04 --device cuda` | raw、LP、r8、r16 |
| 06 | `python train.py run --packet-id im_mae --operator 06 --device cuda` | raw、LP、r8、r16 |
| 07 | `python train.py run --packet-id cf_simclr --operator 07 --device cuda` | raw、LP、r8、r16 |
| 10 | `python train.py run --packet-id random --operator 10 --device cuda` | im_random、cf_random |

`--operator` 填实际执行者的两位编号。初次运行不带 `--resume`。中断后在同一环境、设备和输入上给原命令加 `--resume`。程序跳过已核验的完成项，从最近一次完整保存的轮次继续，中途未完成的轮次重算。只重建图表、JSON 和交接目录时把 `run` 换成 `export`，保留包、执行者、设备与本地目录参数。现有公开文件有差异时停止，先核对差异并自行保留旧版，避免覆盖。

以 02 为例，下面两条命令分别用于中断恢复和已完成包的重新导出。按情况选用，正常跑完会自动导出。

```sh
python train.py run --packet-id cf_mae --operator 02 --device cuda --resume
python train.py export --packet-id cf_mae --operator 02 --device cuda
```

## 方法和输出

[训练配置](../config/experiment.json) 是待冻结方案。所有组 seed 42，使用 08 的分层 8∶1∶1 划分、RGB 整图双三次缩放和 ImageNet 归一化。常规训练与评估输入确定，MAE 无掩码。分类头前取最后归一化的 768 维 CLS。双增强仅供 Alignment，沿用 08 按种子、相对 ID 和视图名固定裁剪与翻转的方法。

| 设置 | 更新参数 | 轮数与优化 |
|---|---|---|
| raw | 无 | 独立推理 A、B 两次，A 为同源参照。 |
| LP | 仅带偏置线性头，骨干冻结且始终 eval | AdamW，0.001，30 轮。训练特征缓存一次，逐轮在固定验证特征上评估，末轮后重新前向提取。 |
| r8、r16 | PEFT 注入 12 层 `blocks.i.attn.qkv` 的 A、B 和独立线性头。Q/K/V 共用一个低秩输入投影，原有权重和偏置冻结。 | AdamW，0.0005，20 轮。两组 alpha 分别为 8、16，alpha/r 都为 1，B 初始为零，dropout 为 0。骨干可训练量 294,912 和 589,824，另加 769 × 类数的头。 |
| random | 全部骨干和线性头 | AdamW，0.0003，30 轮。本地另存训练前特征及距离、范数统计，主表只记训练后结果，不计算预训练漂移。 |

训练组用交叉熵、固定学习率、AdamW 默认 betas、权重衰减 0.01，FP32，禁用 TF32。LP 按 128 个缓存特征更新一次，其余组按 8 个图像的微批累积至 128，尾批按实际样本数平均。验证批量 16。各轮按 42 加轮次单独设置采样流，分类头先于适配器初始化。每轮保存训练与验证 Top-1、损失、耗时、CUDA 峰值和可恢复状态。末轮用于主表，不按测试集或最佳轮选模。CPU 的显存字段为空。

- [01 的预设判据](../hypotheses.md)使用整份验证集。raw 的 `run.json.calibration` 记录 `d0`、`n0` 和 `epsilon_D`、`epsilon_N`，分别取 10⁻⁶ 与两倍对应误差中的较大值。LP 的 `lp_check` 独立记录漂移和平均范数相对差。越界时先排查并复测，交由 01 判定。分类测试只在选模后执行，独立存于 `test.json` 和 `run.json` 的 `final_test`，不回填验证主表。
- [09 的分析接口](metrics.md)读取每组的 `features.npz`、`view1.npz`、`view2.npz`，训练组再读 `predictions.npz`，LP 再读不含偏置的 `head.npy`。定量指标用全量验证集。绘图在每个类别内按 `SHA256("plot/42/" + ID)` 排序，摘要相同时按 ID 排序。cf 每类取 20 张，im 每类取 2 张，均为 2,000 张，跨方法共用 ID 和配色。t-SNE perplexity 30，UMAP 邻居数 15、最小距离 0.1。不同嵌入的平面坐标不可直接相减。
- 本地 `private/runs/<锁摘要前16位>/<包名>/` 下的 `retained.json` 将每行归档号映射到运行目录。目录内保存特征、预测、末轮可训练参数与优化器状态 `last.pt`、逐轮 `history.json`。恢复 LP 和 LoRA 时还要载入相同的冻结骨干。`training_seconds` 累加训练及逐轮验证耗时，`session_seconds` 只统计本次执行该行的用时，均不含后续绘图。CUDA 峰值按轮重置，`run.json` 记录准备、训练和评估期间的最高分配字节数。
- 各行的 `analysis_private/` 保存诊断图，训练组另有训练与验证 Top-1 曲线 `curve.png`，配对组还保留余弦矩阵与 ID 顺序。每个万样本配对矩阵约占 381 MiB。随机基线需为全模型和优化器的原子替换预留额外空间。
- 通过单包检查后，公开候选只有 `inbox/<包名>.json`、`evidence/<包名>/<运行编号>/` 的指定小表、`run.json` 与两张嵌入图。执行者自行核对图表、校准值和训练日志，补 `findings/XX.md` 的 100～200 字解读，再跑 `node merge.mjs --only cf_mae`（替换包名）和 `node check.mjs`。按[提交说明](github.md)将三部分一起发 PR。结构检查无法证明实验来源。

## 03 如何准备发布

`python train.py digests` 只计算两个摘要。`training/protocol.py` 以 UTF-8 源文件字节为基础，将 CRLF 统一成 LF，按相对路径排序，以固定元数据写入无压缩 USTAR。`formula.tar` 包含训练、配置、数据模型、分析绘图、依赖、假设、协议、包与模板、合表程序。`release.tar` 另含回收检查和测试。`lock.json`、运行文档、进度、个人短稿和结果均不参与，避免自引用及其他组提交改变锁。

先复核数据摘要与权重的来源、版本、使用条件和加载结果。原作者直链可以直接登记。候选和运行均会核查实际输入。04 的 CSV 摘要用于验收归档，统一版本锁填写适配后 im.json 的实测摘要。

所有条件满足后，`python train.py candidate --device cuda` 才会逐包检查输入并在 `private/candidate/` 写出两个归档与候选锁。复核归档和代码提交号，把正式源提交号补到本文，再以 PR 交 `lock.json`。训练端验证本地摘要、组内主分支锁和实际使用文件。更改算法、数据、配置或权重必须重新核对版本和已收结果。

维护者可运行 `python -m unittest discover -s tests/03 -v`、`python -m unittest discover -s tests/08 -v`、`python -m unittest discover -s tests/09 -v`、`node --test tests/aggregate.test.mjs` 和 `node check.mjs`。08 的本地额外测试开关见[来源说明](sources.md)。
