"""Rebuild ImageNet-mini or CIFAR-100 comparisons from public CSV files."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from verify_im04_spectra import read_runs


MODELS = (("simclr", "SimCLR"), ("mae", "MAE"))
NAVY, GREEN, ORANGE, PURPLE = "#163D70", "#078177", "#CC5511", "#8051AD"
METHODS = (("lp", "LP", NAVY, "-"), ("r8", "LoRA r8", GREEN, "-"),
           ("r16", "LoRA r16", ORANGE, "--"))


def panels(title, dataset):
    fig, grid = plt.subplots(2, 2, figsize=(11.6, 7.15))
    fig.subplots_adjust(left=.09, right=.97, top=.8, bottom=.11, hspace=.38, wspace=.19)
    fig.text(.5, .965, dataset + "  /  " + title, fontsize=16, weight="bold",
             ha="center", va="top", color="#172D47")
    for col, (_, name) in enumerate(MODELS):
        grid[0, col].set_title(name, fontsize=13, weight="bold", pad=10)
        for ax in grid[:, col]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#A8B5C4")
            ax.tick_params(axis="both", which="both", length=0, pad=6, labelsize=10)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E1E7EE", lw=.85)
    return fig, grid


def save(fig, grid, out):
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .927),
               ncol=len(labels), fontsize=11, frameon=False)
    fig.savefig(out, dpi=170, metadata={"Software": None})
    plt.close(fig)


def curves(data, out, dataset="ImageNet-mini"):
    fig, grid = panels("Top-1 accuracy", dataset)
    for col, (model, _) in enumerate(MODELS):
        for i, (key, limit) in enumerate((("train_top1", 1.02), ("val_top1", .65 if dataset == "ImageNet-mini" else 1.02))):
            ax = grid[i, col]
            for method, label, color, style in METHODS:
                values = data[model, method][key]
                ax.plot(range(1, len(values) + 1), values, style, label=label, color=color,
                        lw=2, marker=".", ms=4.5)
            ax.set(xlim=(.6, 30.5), ylim=(0, limit), xticks=[1, 5, 10, 15, 20, 25, 30])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if i:
                ax.set_xlabel("Epoch", labelpad=6)
    grid[0, 0].set_ylabel("Training", labelpad=8)
    grid[1, 0].set_ylabel("Validation", labelpad=8)
    save(fig, grid, out / "curve.png")


def spectra(data, out, dataset="ImageNet-mini"):
    fig, grid = panels("Feature and classifier spectra", dataset)
    for col, (model, _) in enumerate(MODELS):
        cumulative, singular = grid[:, col]
        for method, label, color, style in METHODS + (("lp", "LP head", PURPLE, "-."),):
            head = label == "LP head"
            if method == "lp" and not head:
                label = "Raw = LP"
            spec = data[model, method]["head" if head else "spec"]
            for ax, key in ((cumulative, "cum"), (singular, "s")):
                ax.plot(range(1, len(spec[key])+1), spec[key], style, lw=1.95, color=color, label=label)
        cumulative.set_xscale("log")
        cumulative.set(xlim=(1, 768), ylim=(0, 1.02))
        for k in (10, 50):
            cumulative.axvline(k, color="#74869D", linewidth=1, ls=":", zorder=1)
        ticks = [1, 3, 10, 20, 50, 100, 250, 768]
        cumulative.set_xticks(ticks, labels=ticks)
        cumulative.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        cumulative.set_xlabel("Number of leading components k (log scale)", labelpad=5)
        singular.set_yscale("log")
        singular.set(xlim=(1, 785), ylim=(1e-6, 3e3), xticks=[1, 128, 256, 384, 512, 640, 768])
        singular.set_xlabel("Component index k", labelpad=5)
    grid[0, 0].set_ylabel("Cumulative energy", labelpad=8)
    grid[1, 0].set_ylabel("Singular value (log scale)", labelpad=8)
    save(fig, grid, out / "spectrum.png")


def distances(data, out, dataset="ImageNet-mini"):
    fig, grid = panels("Mean pairwise distances", dataset)
    for col, (model, _) in enumerate(MODELS):
        for i, (suffix, limit) in enumerate((("cos", .95), ("l2", 50))):
            if dataset == "CIFAR-100":
                peak = max(item["stats"][side+"_"+suffix] for item in data.values()
                           for side in ("intra", "inter"))
                limit = peak * 1.18
            ax = grid[i, col]
            for key, offset, label, color in [("intra", -.18, "Within class", NAVY),
                                              ("inter", .18, "Between classes", GREEN)]:
                values = [data[model, m]["stats"][key + "_" + suffix]
                          for m in ("raw", "lp", "r8", "r16")]
                bars = ax.bar([j + offset for j in range(4)], values, width=.33,
                              label=label, color=color)
                ax.bar_label(bars, fmt="%.3f" if i == 0 else "%.2f", padding=3,
                             color="#172D47", fontsize=9)
            ax.set(ylim=(0, limit))
            ax.set_xticks(range(4), labels=["Raw", "LP", "LoRA r8", "LoRA r16"])
    grid[0, 0].set_ylabel("Cosine distance", labelpad=8)
    grid[1, 0].set_ylabel("Euclidean distance", labelpad=8)
    save(fig, grid, out / "stats.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset", choices=["cf", "im"], default="im")
    args = parser.parse_args()
    if args.dataset == "im":
        records = read_runs(Path(__file__).resolve().parents[1])
        name = "ImageNet-mini"
        args.out = args.out or Path("private/im04-figures")
    else:
        from compare import compilation
        records = compilation()[2]["cf"]
        name = "CIFAR-100"
        args.out = args.out or Path("private/cf-figures")
    args.out.mkdir(parents=True, exist_ok=True)
    for draw in (curves, spectra, distances):
        draw(records, args.out, name)
