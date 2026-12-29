"""Plot the observed supervised baselines and their validation spectra."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from verify_baselines import baselines, rows

NAVY, TEAL, RUST, INK = "#163D70", "#08796C", "#B54D15", "#172D47"


def plot(target):
    records = {r["id"]: (r, meta, base) for r, meta, base in baselines()[1]}
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0))
    fig.subplots_adjust(left=.085, right=.97, top=.872, bottom=.105, wspace=.21, hspace=.5)
    fig.text(.5, .978, "Supervised training from random initialization", color=INK,
             ha="center", va="top", fontsize=16, weight="bold")
    for c, (rid, title) in enumerate((("cf_random", "CIFAR-100"), ("im_random", "ImageNet-mini"))):
        _, meta, root = records[rid]
        ax = axes[0, c]
        ax.set_title(title, fontsize=13, pad=9, color=INK, weight="bold")
        curve = rows(root / "curve.csv")
        for key, label, color, ls in (("train_top1", "Train", NAVY, "-"),
                                      ("val_top1", "Validation", RUST, "--")):
            ax.plot(range(1, 31), [float(r[key]) for r in curve], color=color, label=label,
                    marker="o", ms=3.3, lw=2.0, ls=ls)
        ax.set(xlabel="Epoch", ylabel="Top-1 accuracy", xticks=[1, 5, 10, 15, 20, 25, 30], xlim=(.3, 30.7))
        ax.set_ylim(0, min(1.06, max(.1, ax.get_ylim()[1]*1.18)))
        ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=2.4)
        ax = axes[1, c]
        for base, label, color, ls in ((root/"initial", "Untrained", NAVY, "--"),
                                        (root, "Epoch 30", TEAL, "-")):
            table = rows(base / "spectrum.csv")
            x = [int(i["k"]) for i in table]
            y = [float(i["cumulative_energy"]) for i in table]
            first = next(k for k in x if y[k-1] >= .9)
            ax.plot(x, y, color=color, label=f"{label}  ($k_{{90}}$ = {first})", lw=2.2, ls=ls)
            ax.scatter(first, y[first-1], s=36, color=color, zorder=4, edgecolor="white", lw=.9)
        ax.axhline(.9, color="#93999F", lw=.9, zorder=0, ls=":")
        ax.set(xscale="log", xlim=(1, 768), ylim=(0, 1.04),
               xlabel="Number of leading directions (log scale)", ylabel="Cumulative energy")
        ax.set_xticks([1, 5, 10, 50, 100, 300, 768], labels=[1, 5, 10, 50, 100, 300, 768])
        ax.legend(frameon=False, loc="lower right", fontsize=10, handlelength=2.4)
    for ax in axes.flat:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#A8B5C4")
        ax.tick_params(axis="both", which="both", length=0, pad=5, labelsize=10)
        ax.grid(axis="y", color="#E1E7EE", lw=.85)
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target, dpi=185, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("private/baselines/curve.png"))
    plot(parser.parse_args().out)
