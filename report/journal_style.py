"""Shared figure settings for the single-column Chinese report (164 mm)."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLACK, BLUE, GREY, RUST = "#202020", "#255981", "#757575", "#92492E"
fonts = {f.name for f in font_manager.fontManager.ttflist}
cn = next((f for f in ("SimSun", "Noto Serif CJK SC", "Source Han Serif SC",
                      "Songti SC", "Microsoft YaHei", "Noto Sans CJK SC") if f in fonts), None)
if cn is None:
    raise RuntimeError("绘图需要宋体或 Noto Serif CJK SC 等中文字体。")
latin = "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif"

mpl.rcParams.update({
    "font.family": [latin, cn], "font.size": 8.5, "mathtext.fontset": "stix",
    "axes.labelsize": 8.5, "axes.titlesize": 9, "axes.linewidth": 0.65,
    "axes.edgecolor": BLACK, "axes.labelcolor": BLACK, "text.color": BLACK,
    "axes.titlepad": 5, "axes.labelpad": 3, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.color": BLACK, "ytick.color": BLACK, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1, "lines.markersize": 3.5, "legend.frameon": False,
    "legend.fontsize": 8, "legend.handletextpad": .5, "legend.borderaxespad": .35,
    "legend.labelspacing": .35, "hatch.linewidth": .5, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "path.simplify": False,
})

def save(fig, number):
    """Keep the physical canvas size fixed across figures and preserve source plots."""
    target = ROOT / "contributions" / "01" / "journal" / ("fig" + number) / "stats.png"
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target, dpi=480, metadata={"Software": "Matplotlib"})
    vector = ROOT / "private" / "journal-figures" / f"fig{number}.pdf"
    vector.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(vector, metadata={"CreationDate": None, "Creator": "Matplotlib",
                                  "Title": f"Figure {number}"})
    plt.close(fig)
