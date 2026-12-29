# 08 · 数据与模型复现记录

## 可供 11 引用的实测结果

从 [CIFAR-100 官方页](https://www.cs.toronto.edu/~kriz/cifar.html) 取得 binary 版，核对发布方 MD5 `03b5dce01913d631647c71ecec9e9cb8`。本地压缩包 SHA-256 为 `58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec`。合并官方训练 50,000 张和测试 10,000 张，按细标签分层重划。100 类每类 600 张，每类训练 480、验证 60、测试 60，总数依次为 48,000、6,000、6,000。测试集留作最终评估，结果不可与沿用官方划分的数值直接比较。

本地生成的 cf.json SHA-256 为 `113f8611f5818fca8ff8ae90e6ac74192458679ca999795a6e8a0fd2a43d1aea`，n_val 为 6000。03 请在自己的环境复核后再冻结。

## ImageNet-mini 的可复现抽样方案

08 在 [#11](https://github.com/Truman-min-show/ssl-representation-lab/pull/11) 已交付分层划分和数据入口。维护者补充下列 `im-mini-v1` 方案，供 03 冻结前复核。它是组内定义的子集，尚无真实数据划分摘要。若课程另发指定清单，以指定清单为准，不混用两套版本。

1. 在获准环境准备 [ILSVRC2012](https://www.image-net.org/challenges/LSVRC/2012/) **训练集**，须保留原始文件名和字节，目录为 `train/<WNID>/<WNID>_<数字>.JPEG`。参见 [ImageNet-1K 数据说明及访问条件](https://huggingface.co/datasets/ILSVRC/imagenet-1k)。仅在有使用权限时操作。本工具不下载或分发数据，不直接读取 Parquet。不要混入官方验证、测试图像，也不要使用百类 miniImageNet。
2. 在仓库根目录运行以下命令。第一条的参数替换为完整训练目录，输出 `private/im` 必须尚不存在。若已有指定的平衡子集，跳过第一条。

   ```bash
   python -m sources.prepare_im private/imagenet/train
   python assets.py im private/im
   ```

3. 脚本核对 [1000 个 WNID](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/data/_info/imagenet_synsets.txt) 和 1,281,167 个训练文件。按 WNID 字典序逐类处理，类内按 `SHA256("im-mini-v1/42/" + WNID + "/" + 原文件名)` 升序排列，同值按文件名排序。跳过全局已有的相同文件内容，逐类取满 100 张，原样复制到本地。类表和数量校验无法证明母集来源，仍须核对本地数据版本与授权。
4. 第二条沿用 08 的独立划分规则，预期训练、验证、测试分别为 80,000、10,000、10,000。各执行者核对 `private/im.json` 的 SHA-256、类别和数量，确认相同后由 03 写入锁。不同则排查来源、文件名或重编码，禁止只复制别人的摘要。原图、索引和绝对路径均不入库。

## 预训练骨干

- MAE 采用 [timm 模型卡](https://huggingface.co/timm/vit_base_patch16_224.mae) 所列 ViT-B/16，CC BY-NC 4.0。ImageNet-1k 自监督预训练，目标是从可见图块重建被遮挡区域的像素，见 [MAE 原文](https://arxiv.org/abs/2111.06377)。[model.safetensors](https://huggingface.co/timm/vit_base_patch16_224.mae/blob/main/model.safetensors) 文件版本 9085cfd，发布 SHA-256 为 `78f46071f3e02ef39b9686a54c69b2f36c9d7f2c57f3ea5ca9ffc2d62ce4c3ba`。仅加载编码器，整图无掩码。
- SimCLR 以同图双增强为正对、批内其他图像为负例进行对比学习。自然图像方案优先。[SLIP 发布表](https://github.com/facebookresearch/SLIP#vit-base) 与 [架构代码](https://github.com/facebookresearch/SLIP/blob/main/models.py) 对应 SIMCLR_VITB16，YFCC15M，25 轮。[候选文件](https://dl.fbaipublicfiles.com/slip/simclr_base_25ep.pt) 是作者直链。使用 timm 构造模型不能证明权重由 timm 发布。尚缺同源 HF/timm 公开版本或课程方对直链的认可，需核对权重使用条件，正式加载器继续拒绝该来源。不可替换成 MoCo v3、SLIP 联合目标或 ResNet。两套预训练数据和配方不同，不能把观测差异全部归因于目标函数。

### 自然图像 SimCLR 技术预检

在 08 提供的线索上，维护者核对了 Meta 发布的 `simclr_base_25ep.pt`。实测大小 1,281,764,981 字节，SHA-256 为 `c597f769357088924f8f88718c7964084e66495d0045eff1adc0b018007397c4`。本地按 8 MiB 分块计算的 ETag 与发布端一致。SHA-256 是本次下载记录，未见作者另行公布的 SHA-256。

在 Python 3.11、torch 2.10.0 CPU、torchvision 0.25.0、timm 1.0.15、NumPy 2.2.6 下，运行：

```bash
python -m sources.check_candidates slip-simclr private/simclr_base_25ep.pt
```

仅对匹配上述摘要的文件执行受限加载。核对模型标记和 epoch，仅提取 `module.visual.` 下的骨干，排除投影头和优化器。150 个状态项严格匹配。用 224×224 合成 RGB 输入经 ImageNet 标准归一化，整图得到 196 个图块和 1 个 CLS，CLS 为 768 维、数值有限且重复推理一致。此预检不授权正式训练。后续若找到 HF/timm 发布版，须核对来源及骨干参数后再接入。若课程方允许使用原直链，仍须由 03 复验并冻结版本。

### 同源电镜备选预检（不接入正式实验）

[DL4EM 发布的同源对照](https://huggingface.co/DL4EM/physics-aligned-ssl/tree/62499afceaad5a072d77555291781b0a9d688fbd/4dstem) 中，选取 `simclr_original/encoder.pt` 和 `mae_original/encoder.pt`。模型卡标注 MIT。两者均用 4D-STEM 单通道模拟衍射图预训练，`original` 表示增强方式，训练数据仍属于电镜领域。两者只能成对评估，不能无说明地用其中一份替换自然图像方案。启用前还需统一 RGB 适配、归一化与对照组设计，并重新确认解释边界。

按 [源编码器](https://github.com/DL4EM/physics-aligned-ssl/blob/d4b6524dc545cb14315af5be24d6207b410fa880/em_ssl/models/encoders/vit_em.py) 保留单通道输入、16 像素图块和 LayerNorm 的 1e-5，映射图块投影层键名。校验摘要后仅通过受限加载器读取权重。在上述相同环境下，用 224×224 合成输入实测，两份模型各 150 个状态项严格匹配，均产生 197 个 768 维向量，两次 CLS 输出一致。没有训练或测量分类性能。

```bash
python -m sources.check_candidates em-simclr private/em-simclr.pt
python -m sources.check_candidates em-mae private/em-mae.pt
```

两个文件的发布 SHA-256 均在 [核验脚本](../sources/check_candidates.py) 中固定，已与下载文件比对。示例文件名为本地别名。脚本只报告兼容性，不修改锁或正式加载入口。

## 03 接入

在隔离环境安装匹配的 torch、torchvision、timm==1.0.15、safetensors、Pillow 和 numpy。文件只存 private/。在仓库根目录执行以下命令，第二条仅在取得认可子集后运行。

```bash
python assets.py cf private/cf.tar.gz
python assets.py im private/im
python -m unittest discover -s tests/08 -v
node check.mjs
```

索引为紧凑 JSON，键排序、ASCII 转义、无尾换行。classes 下标即标签，cf 沿用官方 fine_label_names，im 按目录名排序。每行保存相对 ID、整数标签、记录或文件 SHA-256。cf 的 ID 由原分区和五位零基行号组成，im 用斜杠路径。拒绝重复 ID，未做视觉近重复检测。各类按 SHA-256(UTF-8("42/" + ID)) 排序，前十分之一验证、接下来十分之一测试、余下训练，各集合再按 ID 排序。每次构造重扫内容并比对摘要，建议复用数据集实例。

```python
import json
from pathlib import Path
from assets import build_dataset, load_backbone

cfg = json.loads(Path("lock.json").read_text(encoding="utf8"))
cfg.update(roots={"cf": "private/cf.tar.gz", "im": "private/im"},
           paths={"mae": "private/mae.safetensors"})
val = build_dataset("cf", "val", "eval", cfg)
encoder = load_backbone("mae", cfg)
```

split 取 train、val、test。每项含 sample_id、label、image。train 和 eval 均将 RGB 整图双三次缩放到 224×224，转至 [0,1] 后按 ImageNet 均值 (0.485,0.456,0.406) 和标准差 (0.229,0.224,0.225) 归一化。aug1、aug2 用 42、ID 和视图名确定随机流，在缩放后随机裁取边长 168 至 224 的正方形，恢复到 224，水平翻转概率 0.5。此增强方案待 03 冻结。按 ID 配对，验证集始终一致。

source 取 mae 或 random，返回 eval 状态、无分类头的 timm ViT，输出 [B,768]。检查 196 个图块加 CLS、两次前向一致性和有限值。冻结、LoRA 注入及训练模式由 03 控制。测试环境变量 CHECK08=1 启用真实 cf 和随机模型，CHECK_MAE=1 启用本地 MAE。不要上传文件、索引或缓存。

## 本地复核结果

MAE 通过 HF 镜像取得，343,208,550 字节，本地 SHA-256 与上述发布值逐位一致。CPU 环境 torch 2.12.1、torchvision 0.27.1、timm 1.0.15、safetensors 0.8.0。150 个状态项严格加载成功，真实 MAE 和随机模型均通过整图 CLS 重复前向检查。该检查使用固定合成输入，不代表训练或分类结果。
