# 03 · 统一训练、提取和交接

**按包推进。** 先看[协调表和最新回复](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735)。仅检查环境和输入用 `preflight`。单包独立实验用 `trial`，按[独立成果](submit.md#独立成果)提交。`run` 和 `export` 专供小组 main 发布[同一把锁](../lock.json)后的统一汇总包。[03 复核记录](../status/03.md)列出了适用范围和已有结果的用法。

**已经开始的实验保留原版本。** 例如在 `b561d96` 开始的 `trial` 保留原工作目录与私有目录，另开干净目录查看新版。不要给历史结果补锁、把 `trial` 改成 `run` 续跑，或为了对齐目录重复训练。下文命令中的编号是示例，各包主责和实际执行者可能不同，先查[运行来源表](../report/run-sources.md)与 [#13 的交接记录](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)。

**恢复前先确认原进程已停。** 同一目录一次只允许一个恢复进程。`--resume` 会检查运行记录，不提供进程互斥。`trial` 在 Git 仓库中记录当前提交，在无法取得提交的源码归档中记录 `archive-<release_sha256>`。即使源码内容一致，这两种标识也不同。恢复时保留原来的运行方式，不要改写绑定记录。只需核对指标时直接读取原始证据。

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
| `python train.py verify-lock` | 只用标准库，重建两份代码归档的摘要并比对本地 `lock.json` 全部字段。可在 PR 中复核。不会访问网络、读取私有数据或确认上游已发布。 |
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

02、07、10 请对照 [08 的新版复核](https://github.com/Truman-min-show/ssl-representation-lab/pull/19)和 [03 的独立重建](../status/03.md)，不要各自调整划分。CIFAR 须有 60,000 个不同 ID、100 类，每类训练、验证、测试为 480、60、60。`pixels.across` 和 `train_only_feasibility.same_label_exchanges` 均为 0，所有重复像素组只在训练集。锁使用新版 `cf.json`（`f4546208…`）以及 04 原划分适配后的 `im.json`（`988fc2da…`）。旧 CIFAR 预览版（`113f8611…`）和 04 原始 CSV（`4dde23f1…`）均不能代填。核对[完整摘要](../config/sources.json)，只在 GitHub 记录摘要和计数。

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

准备新工作目录时，先在仓库根目录执行以下两条只读命令。第一条检查当前工程和资源登记，第二条额外核对小组主分支的锁并打印 `release_commit`。两条命令均不加载私有图像或模型，也不会启动训练。`pr1-v1` 首次发布时该提交以 `3439a3a` 开头，区别于源码提交 `8c0a4f2` 与合并提交 `770b6f3`。[版本与实际用法](../status/03.md#版本与报告对应关系)

```sh
python train.py verify-lock
python -c "from training.protocol import published_lock; print(published_lock()[1])"
```

| 主责 | 整包命令示例（执行前核对实际 `--operator`） | 运行顺序 |
|---|---|---|
| 02 | `python train.py run --packet-id cf_mae --operator 02 --device cuda` | raw、LP、r8、r16 |
| 04 | `python train.py run --packet-id im_simclr --operator 04 --device cuda` | raw、LP、r8、r16 |
| 06 | `python train.py run --packet-id im_mae --operator 06 --device cuda` | raw、LP、r8、r16 |
| 07 | `python train.py run --packet-id cf_simclr --operator 07 --device cuda` | raw、LP、r8、r16 |
| 10 | `python train.py run --packet-id random --operator 10 --device cuda` | im_random、cf_random |

`--operator` 填实际执行者的两位编号。初次运行不带 `--resume`。中断后在同一环境、设备和输入上给原命令加 `--resume`。程序先核对整包已有的运行记录与完成文件摘要，跳过完整项，从最近一次保存的轮次继续，中途未完成的轮次重算。如果提示 `no matching run`，先查原版本、运行模式、`--private` 路径和 [#13](https://github.com/Truman-min-show/ssl-representation-lab/issues/13) 交接记录，避免删掉参数后误开新任务。

只重建图表、JSON 和交接目录时把 `run` 换成 `export`，保留包、执行者、设备与本地目录参数。现有公开文件有差异时停止，先核对差异并保留旧版。`trial` 的独立证据只在私有目录分析，不能借 `export` 转入 `inbox/`。

以 02 为例，下面两条命令分别用于中断恢复和已完成包的重新导出。按情况选用，正常跑完会自动导出。

```sh
python train.py run --packet-id cf_mae --operator 02 --device cuda --resume
python train.py export --packet-id cf_mae --operator 02 --device cuda
```

## 方法和输出

统一包使用 [pr1-v1 的训练配置](../config/experiment.json)，seed 42，按上述两个索引分层 8∶1∶1 划分，RGB 整图双三次缩放和 ImageNet 归一化。常规训练与评估输入确定，MAE 无掩码。分类头前取最后归一化的 768 维 CLS。双增强仅供 Alignment，沿用 08 按种子、相对 ID 和视图名固定裁剪与翻转的方法。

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

## 复核与重新发布

本版归档的源码提交为 [`8c0a4f2e647f292d934c0f1f697c0b9310d28576`](https://github.com/Truman-min-show/ssl-representation-lab/commit/8c0a4f2e647f292d934c0f1f697c0b9310d28576)。后续提交单独放入锁和说明。复核完整发布版时请检出含 `lock.json` 的版本，先执行 `python train.py verify-lock`。训练记录中的 `release_commit` 取自小组 main 最近引入该锁的提交，与上面用于重建归档的源码提交分开记录。

`python train.py digests` 只计算两个摘要。[归档程序](../training/protocol.py)将 CRLF 统一成 LF，按相对路径排序，以固定元数据写入无压缩 USTAR。`formula.tar` 包含训练、配置、数据模型、04 重建脚本与依赖、分析绘图、假设、协议、包与模板、合表程序。`release.tar` 另含 Python 和 Node 测试、回收检查、测试所需的 `.gitignore` 与 04 的 Windows 入口。`lock.json`、本页、README、进度、个人短稿和实验结果不参与。改动任一归档成员后都要复核摘要，包括检查脚本和测试。

重新发布时，由 03 在干净源码上核对数据与权重的来源、使用条件、版本和实际文件。运行 `python train.py candidate --device cuda` 逐包检查输入，全部通过后在 `private/candidate/` 写出两个归档和候选锁。对照 Git 文件内容、[锁模板](../lock.example.json)和真实摘要，由 PR 提交根目录的 `lock.json` 和说明。审核后同步小组 main，`run` 和 `export` 才能通过发布校验。算法、数据、配置或权重有变化时，先复核已收结果的适用范围。

维护者可运行 `python -m unittest discover -s tests/03 -v`、`python -m unittest discover -s tests/08 -v`、`python -m unittest discover -s tests/09 -v`、`node --test tests/aggregate.test.mjs` 和 `node check.mjs`。08 的真实测试开关见[来源说明](sources.md)。仓库 `private/` 下已有 im04 三件套与 `im.json` 时，设置环境变量 `CHECK_IM04=1` 后运行 03 测试，可逐张解码并核对 100,000 条内容及 RGB 摘要、标签、划分、绘图配额。此项只做数据完整性检查。
