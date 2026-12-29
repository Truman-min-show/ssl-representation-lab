# 一键复现 04 的 ImageNet-mini 子集

给 03、06、08、10 和希望复核的组员。目标是得到和 04 预实验逐字节一致的 10 万张图片、划分索引和来源说明。运行只用 CPU，无需租卡。01 已复现原始归档，统一入口直接读取这份划分。开始实验前先看 [#13](https://github.com/Truman-min-show/ssl-representation-lab/issues/13)。

## 怎么跑

先确认你有权访问和使用[指定版本的源数据](https://huggingface.co/datasets/mlnomad/imagenet-1k-224/tree/d9e99f3b3b356abef801094154a0595729ac0818)。准备 64 位 Python 3.11（含 venv 和 pip）、约 6 GB 可用磁盘和可访问 PyPI、Hugging Face 的网络。首次要下载约 2.92 GB 源分片及依赖，抽样后图片包约 1.33 GB。

使用小组仓库已审核的 main，记录当前提交号。脚本从源站获取分片，组内不分发图片。

**Windows**　双击解压后的 `tools/im04/reproduce.cmd`。如果电脑有多个 Python 版本，也可在仓库根目录打开 PowerShell 执行以下命令。

```powershell
py -3.11 tools/im04/reproduce.py
```

若 `py` 找不到已安装的 3.11，可在已激活的 Python 3.11 环境运行 `python tools/im04/reproduce.py`，或用该解释器的完整路径启动。双击入口会优先复用已创建的专用环境。

**Linux / macOS**　在仓库根目录执行以下命令。

```bash
python3.11 tools/im04/reproduce.py
```

脚本在 `private/im04/.venv` 创建独立环境并安装本目录的依赖，不修改训练环境。每个分片都要通过 SHA-256 校验才会参与抽样。看到三行 `SHA256 OK` 和以下结果即可。

```text
PASS 1000 classes | train 80000 | val 10000 | test 10000
```

## 交给统一工程

在仓库根目录使用主工程环境执行 `python assets.py im private/im04/imagenet-mini`。它直接读取归档，保留原划分。与[实测索引摘要](../../docs/sources.md)核对。在 #13 报告运行 ID、版本、数量和摘要即可，不上传索引。

## 文件在哪里

| 仓库内的本地路径 | 用途 |
|---|---|
| `private/im04/imagenet-mini/images.tar` | 10 万张 224 × 224 图像，归档内按划分和数字标签分目录 |
| `private/im04/imagenet-mini/index.csv` | 每张图的 ID、标签、划分、分片和行号、归档位置、内容及像素摘要 |
| `private/im04/imagenet-mini/source.json` | 来源版本、分片摘要、抽样方法、计数、归档与索引摘要 |
| `private/im04/cache/` | 6 个源分片和下载中的临时文件 |

只需复核时，原命令加 `--verify-only`。组内只回报版本、计数和校验结果。不要提交 private 下的图片、索引、缓存或本机路径。这里的 CSV 不能直接代替 08 的 `private/im.json`，也不要对现有划分再次随机切分。

## 怎么确认是同一批

只读训练分片 00000 至 00005，按原行序每类最多取前 116 个候选。用同一个 NumPy 随机数生成器（种子 42）依次打乱 0 至 999 类的候选，检查可解码性、尺寸并按 RGB 像素全局去重。每类依次取 80 张训练、10 张验证、10 张测试。此方法只检查完全相同的像素，前六个分片也可能有顺序偏差。与按原始 ILSVRC 文件名选图的方案不同。

| 文件 | 04 预实验 SHA-256 |
|---|---|
| images.tar | `8a1c01fd75161987046816f35a9decbd2416f77a1111b2564733c50d28d67fd1` |
| index.csv | `4dde23f1ffbfe39f23295a0f6602b7737a0dd8bcc71fe7a3fda351896dee5841` |
| source.json | `46a434a9c33f9bdcabbb0a8ac72bdbed0cf2a3f8d849e728bfe1c108e196cb88` |

## 中断或报错

- 下载中断后重跑同一命令。已完成分片会重新核验，未完成分片优先续传。若在解码或打包时中断，则复用源分片重新生成。
- 已有六个原始 Parquet 文件时，在命令末尾加 `--cache "分片所在目录"`。独立环境装好后可以再加 `--offline`，缺文件时会停止。
- 已存在输出目录时只做校验。若校验失败，先保留并移走异常输出目录或报错指出的损坏分片，再重跑。遇到 401/403，先核对源站权限。不要忽略校验错误。
- 向组里反馈时可贴脱敏报错、系统和 Python 版本。请勿公开登录凭据或含签名的下载链接。
