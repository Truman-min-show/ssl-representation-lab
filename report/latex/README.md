# 项目一第一小组 · 单栏中文排版

**GitHub 公开仓库**　<https://github.com/Truman-min-show/ssl-representation-lab>

项目导读、文献综述、实验报告和假设校验均使用 A4 纸和 XeLaTeX。公开版统一署名“项目一第一小组”，保留 GitHub 公开头像和协作链接，不附成员姓名表。

**[下载匿名提交包](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/ssl-representation-lab-v1.0.0-public.zip)** · [v1.0.0 发布说明与附件](https://github.com/Truman-min-show/ssl-representation-lab/releases/tag/v1.0.0)

| PDF 下载 | 排版源码 | 内容 | 网页阅读 |
|---|---|---|---|
| [项目导读 · 1 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/guide.pdf) | [guide.tex](guide.tex) | 研究问题、主要发现、项目协作与代码。 | [仓库首页](../../README.md) |
| [文献综述 · 9 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/literature.pdf) | [literature.tex](literature.tex) | 自监督视觉表征在微调中的保留与变化。 | [文献综述](../../review/literature.md) |
| [实验报告 · 26 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/experiment.pdf) | [experiment.tex](experiment.tex) | 分类性能、表征几何与子空间分析，附实验总表和协作记录。 | [实验报告](../experiment.md) |
| [假设校验 · 2 页](https://github.com/Truman-min-show/ssl-representation-lab/releases/download/v1.0.0/validation.pdf) | [validation.tex](validation.tex) | 按训练前登记的方向核对 H1a、H1b、H2、H3 和 H4。 | [假设校验](../../audit/validation.md) |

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

项目导读与实验报告附录 B 收录[仓库首页贡献者截图](../../contributions/01/team/contributors/stats.png)，显示全组 11 人参与。综述的旋转示意和附录 B 的协作流程图为内嵌 TikZ 矢量图。流程图下方的统计截于 [PR #30 合入](https://github.com/Truman-min-show/ssl-representation-lab/pull/30)时，按北京时间的合入日期统计主分支 PR，并对发起账号累计去重。图中仅展示全组数据。

[运行总表](../../audit/observed.csv)和[复核方法](../../audit/README.md)列出计算依据和复现条件。网页与 PDF 的图表分别编号。
