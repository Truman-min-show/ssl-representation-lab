# 项目一第一小组 · 单栏中文排版

**GitHub 公开仓库**　<https://github.com/Truman-min-show/ssl-representation-lab>

项目导读、文献综述、实验报告和假设校验均使用 A4 纸和 XeLaTeX。公开版统一署名“项目一第一小组”，保留 GitHub 公开头像和协作链接，不附成员姓名表。

**[下载匿名提交包](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/ssl-representation-lab-v1.2-public.zip)** · [v1.2 发布说明与附件](https://github.com/Truman-min-show/ssl-representation-lab/releases/tag/v1.2)

| PDF 下载 | 排版源码 | 内容 | 网页阅读 |
|---|---|---|---|
| [项目导读 · 1 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/guide.pdf) | [guide.tex](guide.tex) | 研究问题、主要发现、项目协作与代码。 | [仓库首页](../../README.md) |
| [文献综述 · 8 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/literature.pdf) | [literature.tex](literature.tex) | 自监督视觉表征在微调中的保留与变化。 | [文献综述](../../review/literature.md) |
| [实验报告 · 24 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/experiment.pdf) | [experiment.tex](experiment.tex) | 分类性能、表征几何与子空间分析，附实验总表、成员分工和两套数据的重复实验。 | [实验报告](../experiment.md) |
| [假设校验 · 2 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.2/validation.pdf) | [validation.tex](validation.tex) | 按训练前登记的方向核对 H1a、H1b、H2、H3 和 H4。 | [假设校验](../../audit/validation.md) |

## 生成 PDF

下载提交包后，可在 `05_LaTeX源码` 中按随附的编译说明独立排版。下列命令适用于完整克隆的仓库。

使用含 ctex、fontspec、amsmath、amssymb、booktabs、array、tabularx、geometry、graphicx、xcolor、fancyhdr、TikZ 与 hyperref 的 TeX Live 环境。字体为宋体、黑体、仿宋、楷体、Times New Roman、Consolas 和 Latin Modern Mono。未安装这些字体的系统需在本机选用许可范围内的替代字体，换字体后检查换行和页码。

保留完整目录结构，先在仓库根目录创建 `private/typeset`。下面是 PowerShell 的编译示例。运行两遍以生成书签和交叉链接。编译不启动训练，也不访问私有数据。

```powershell
New-Item -ItemType Directory -Force -Path private/typeset | Out-Null
Push-Location report/latex
try {
    foreach ($file in 'guide.tex', 'literature.tex', 'experiment.tex', 'validation.tex') {
        foreach ($pass in 1, 2) {
            xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=../../private/typeset $file
            if ($LASTEXITCODE) { throw "XeLaTeX failed for $file" }
        }
    }
} finally {
    Pop-Location
}
```

项目导读与实验报告附录 B 收录[仓库首页贡献者截图](../../contributions/01/team/contributors/stats.png)，显示全组 11 人参与。综述的旋转示意图用 TikZ 绘制。图 B1 的[每日统计](../team_daily.csv)截至北京时间 2026 年 12 月 30 日 17 时 03 分，即 [PR #42 合入](https://github.com/Truman-min-show/ssl-representation-lab/pull/42)时。按北京时间的合入日期统计主分支的 40 项 PR，按发起账号累计去重得到 11 人。表 B1 列出职责、成果和相关 PR。

[运行总表](../../audit/observed.csv)和[复核方法](../../audit/README.md)列出计算依据和复现条件。网页与 PDF 的图表分别编号。

## 重绘实验报告的统计图

在仓库根目录运行以下命令。核验脚本读取公开记录，绘图另需 NumPy、Matplotlib（发布版使用 3.10.9）、Pillow 和中文字体。发布版使用宋体与 Times New Roman，脚本也支持 Noto Serif CJK SC 等字体。

```sh
python contributions/02/analysis02.py
python audit/verify_repetition.py
python report/plot_journal.py
```

[绘图脚本](../plot_journal.py)按 164 mm 栏宽生成图 1–3、5–6、9–15、B1 和 C1。网页使用 `contributions/01/journal/` 下的 480 dpi PNG，XeLaTeX 优先读取 `private/journal-figures/` 下的同编号矢量 PDF。未运行脚本时会使用仓库中的 PNG。修改统计数据后需先重绘。发布包已在 `05_LaTeX源码/figures/vector/` 中附上矢量图。

图 4、7、8 沿用实验生成的二维投影，重新拟合需要原始高维特征。图 C1 对照两个数据集各自的两次同种子训练，数据版本与来源见[实验来源表](../run-sources.md)。
