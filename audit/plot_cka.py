"""Validate class-preserving controls and paired validation counts; optionally plot."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path.cwd()
METHODS = ("lp", "r8", "r16")


def data(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def check(ok, where):
    if not ok:
        raise ValueError(where)


def verify():
    record = data("audit/cka.json")
    check(record["purpose"] == "post_hoc_validation_only" and record["operator"] == "01"
          and record["raw_equals_lp"] is True and record["n_val"] == 6000
          and record["classes"] == 100 and record["per_class"] == 60
          and record["split_sha256"] == data("config/sources.json")["cf"]["split_sha256"]
          and list(record["runs"]) == list(METHODS), "population")
    n = record["n_val"]
    for model, owner in (("simclr", "07"), ("mae", "02")):
        src = data("contributions/"+owner+"/summary.json")
        check(src["manifest_sha256"] == record["manifests"]["cf_"+model] and
              src["manifest"]["datasets"]["cf"]["split_sha256"] == record["split_sha256"], model)
        for method in METHODS:
            counts = record["runs"][method]["counts"]
            rid = "cf_"+model+"_"+method
            entry = next(r for r in src["runs"] if r["id"] == rid)
            check(entry["n_val"] == n and abs(entry["metrics"]["top1"]*n-
                  counts["both"]-counts[model+"_only"]) < 1e-8, rid)
    for method, entry in record["runs"].items():
        a, g = entry["counts"], entry["geometry"]
        check(all(type(v) is int and 0 <= v <= n for v in a.values()), method)
        delta = a["mae_only"]-a["simclr_only"]
        check(sum(a[k] for k in ("both", "neither", "simclr_only", "mae_only")) == n and
              a["both_wrong_same"] <= a["neither"] and
              a["same_prediction"] == a["both"]+a["both_wrong_same"] and
              sum(a["classes_"+c] for c in ("simclr", "mae", "tied")) == 100 and
              a["classes_mae"] <= a["mae_only"] and a["classes_simclr"] <= a["simclr_only"] and
              a["classes_mae"]-60*a["classes_simclr"] <= delta <=
              60*a["classes_mae"]-a["classes_simclr"], method)
        check(all(math.isfinite(v) and v >= 0 for v in g.values()), method)
        total = math.sqrt(g["xx"]*g["yy"])
        within = math.sqrt(g["rxrx"]*g["ryry"])
        check(total >= within > 0, method)
        expected = {"cka": g["xy"]/total, "residual_cka": g["rxry"]/within,
                    "matched_class_null": (g["centroid_term"]+g["residual_expectation"])/total,
                    "residual_null": g["residual_expectation"]/within}
        for key, value in expected.items():
            check(abs(value-g[key]) < 1e-12 and 0 <= value <= 1, method+"/"+key)
    return record["runs"]


def draw(results, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    navy, blue, gold, grey = "#153F68", "#267F79", "#ECB264", "#E0E6E9"
    ink, edge = "#142C44", "#526379"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.58),
                                      gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.05, right=.965, bottom=.145, top=.728, wspace=.19)
    for ax in (left, right):
        ax.set_ylim(-.45, 2.45)
        ax.set_yticks([2, 1, 0], ["LP", "R8", "R16"])
        ax.tick_params(axis="both", which="both", length=0, pad=7, labelsize=10.7,
                       labelcolor=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grey, lw=.7)
        ax.spines[:].set_visible(False)
    chart = [("both", navy, "Both correct"), ("simclr_only", blue, "SimCLR only"),
             ("mae_only", gold, "MAE only"), ("neither", grey, "Both wrong")]
    left.set(xlim=(0, 6000), xticks=[0, 1500, 3000, 4500, 6000])
    left.xaxis.set_major_formatter(PercentFormatter(6000))
    right.set(xlim=(-.010, .357), xticks=[0, .1, .2, .3])
    for y, method in zip((2, 1, 0), METHODS):
        a, g = results[method]["counts"], results[method]["geometry"]
        start = 0
        for key, color, _ in chart:
            v = a[key]
            left.barh(y, v, left=start, height=.54, color=color, linewidth=.9, edgecolor="white")
            left.text(start+v/2, y, f"{v:,}", ha="center", va="center",
                      color="white" if color in (navy, blue) else ink, fontsize=10, weight="bold")
            start += v
        lo, hi = g["matched_class_null"], g["cka"]
        right.plot([lo, hi], [y, y], color="#91ACBB", lw=2.2, zorder=2)
        for v, dx, col, mark, face, desc in [
                (lo, -7, edge, "o", "white", "Within-class shuffle (mean)"),
                (hi, 7, blue, "D", blue, "Same image")]:
            right.scatter(v, y, marker=mark, edgecolors=col, linewidths=1.5, color=face, s=50,
                          label=desc if y == 2 else None, zorder=3)
            right.annotate(f"{v:.3f}", (v, y), (dx, 0), textcoords="offset points",
                           ha="right" if dx < 0 else "left", va="center", color=col,
                           fontsize=10.5, weight="bold")
    for ax, title in [(left, "Paired outcomes  /  6,000 validation images"),
                      (right, "Linear CKA  /  SimCLR and MAE")]:
        fig.text(ax.get_position().x0, .944, title, weight="bold", color=ink, va="center",
                 fontsize=13.25)
    left.legend(handles=[Patch(color=c, label=l) for _, c, l in chart], loc="lower left",
                bbox_to_anchor=(0, 1.03), borderaxespad=0, frameon=False, ncol=4, fontsize=9.15,
                columnspacing=1., handlelength=.94, handletextpad=.46)
    right.legend(loc="lower left", bbox_to_anchor=(0, 1.03), borderaxespad=0, frameon=False,
                 ncol=2, fontsize=9.25, handlelength=1.1, columnspacing=1.3)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=185, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify()
    for key, row in result.items():
        g = row["geometry"]
        print(key, "linear CKA", f"{g['cka']:.6f}", "class shuffle", f"{g['matched_class_null']:.6f}")
    if args.out:
        check(args.out.suffix.lower() == ".png", "PNG required")
        draw(result, args.out)
