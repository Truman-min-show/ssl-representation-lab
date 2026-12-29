"""Check the paired input intervention. With --out, plot the three observed comparisons."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("simclr", "mae")
MEASURES = ("uniformity", "ratio_cos")


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def validate():
    doc = read("resolution.json")
    cifar, im = read("cf-raw.json"), read("im04-raw.json")
    lock = json.loads(Path("lock.json").read_text(encoding="utf-8"))
    check(doc["purpose"] == "post_hoc_validation_only" and doc["operator"] == "01"
          and doc["weights"] == cifar["weights"] == lock["weights"] and
          doc["split_sha256"] == im["split_sha256"] == lock["datasets"]["im"]["split_sha256"]
          and doc["n_val"] == im["n_val"] == 10000 and doc["eval_batch"] == im["batch"] == 16
          and doc["precision"] == "fp32" and doc["seed"] == 42 and
          doc["resize"] == "RGB/Pillow bicubic 224-32-224" and
          doc["release_sha256"] == lock["release_sha256"], "input/version")
    check(cifar["n_val"] == 6000 and cifar["split_sha256"] ==
          lock["datasets"]["cf"]["split_sha256"], "cf")
    results = doc["results"]
    for model in MODELS:
        check(-1 <= results[model]["mean_paired_cos"] <= 1, model)
        for condition in ("native", "via32"):
            m = results[model][condition]
            check(0 <= m["intra_cos"] <= 2 and 0 < m["inter_cos"] <= 2 and
                  0 < m["norm_mean"] < math.inf and
                  0 <= m["intra_l2"] < math.inf and 0 < m["inter_l2"] < math.inf and
                  math.isclose(m["intra_cos"]/m["inter_cos"], m["ratio_cos"], rel_tol=0, abs_tol=1e-12),
                  condition)
            avg = (m["intra_cos"]*im["n_intra"] + m["inter_cos"]*im["n_inter"]) / 49995000
            check(-4*avg-1e-12 <= m["uniformity"] <= 0, condition)
        # Different environments. Compare only these two aggregate measures to the prior control.
        for key in MEASURES:
            check(abs(results[model]["native"][key]-im[model][key]) < 1e-6, model+"/"+key)
    table = {}
    for key in MEASURES:
        observed = []
        for condition in ("native", "via32"):
            diff = results["mae"][condition][key]-results["simclr"][condition][key]
            check(abs(diff-doc["mae_minus_simclr"][condition][key]) < 1e-12, key)
            observed.append(diff)
        baseline = cifar["mae"][key]-cifar["simclr"][key]
        check(abs(baseline-cifar["mae_minus_simclr"][key]) < 1e-12, key)
        table[key] = observed+[baseline]
    return table


def draw(table, target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    navy, teal, grey = "#163D70", "#078177", "#798896"
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.75))
    fig.subplots_adjust(left=.221, right=.985, top=.74, bottom=.155, wspace=.19)
    fig.text(.032, .91, "Frozen encoders   /   MAE minus SimCLR", fontsize=15, weight="bold",
             color="#172D47", va="center")
    labels = ("ImageNet-mini   224", "Same set   224 → 32 → 224", "CIFAR-100   32 → 224")
    for i, (key, title, limits, ticks) in enumerate((
            ("uniformity", "Uniformity", (-.35, .495), [-.2, 0, .2, .4]),
            ("ratio_cos", "Within / between cosine distance", (-.08, .161), [-.05, 0, .05, .10]))):
        ax = axes[i]
        ax.set_title(title, weight="bold", fontsize=12, pad=12, color="#172D47")
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_yticks([2, 1, 0], labels if i == 0 else [""]*3)
        ax.tick_params(axis="both", which="both", length=0, pad=7, labelsize=10.5)
        ax.set_ylim(-.45, 2.45)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7EB")
        ax.spines[:].set_visible(False)
        ax.axvline(0, color="#718295", lw=1)
        ax.axhline(.5, color="#9DAFBB", lw=.85, ls="--")
        for y, value, color in zip((2, 1, 0), table[key], (navy, teal, grey)):
            ax.plot([0, value], [y, y], color=color, lw=3, solid_capstyle="butt")
            ax.scatter([value], [y], s=66, color=color, edgecolor="white", zorder=3, lw=1)
            ax.annotate(f"{value:+.6f}", xy=(value, y), textcoords="offset points",
                        xytext=(7 if value >= 0 else -7, 0), color=color, va="center",
                        ha="left" if value >= 0 else "right", weight="bold", fontsize=10)
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target, dpi=185, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional PNG path for the chart")
    args = parser.parse_args()
    results = validate()
    for name, values in results.items():
        print(name, "native, via32, CIFAR:", *(f"{x:+.6f}" for x in values))
    if args.out:
        if args.out.suffix.lower() != ".png":
            raise ValueError("expected a PNG")
        draw(results, args.out)
