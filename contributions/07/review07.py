"""Check the four published cf_simclr runs. Only --plot writes a file."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = ["cf_simclr_" + name for name in ("raw", "lp", "r8", "r16")]

# Paired counts reported by 01 in README.md, PR #29. Top-1 alone cannot identify these.
CORRECTED, REGRESSED = 383, 327


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def correct(rate, n):
    count = round(n * rate)
    check(0 <= rate <= 1 and abs(n * rate - count) < 1e-8, f"invalid Top-1 {rate} for n={n}")
    return count


def geometry(stats, n):
    """Check pair counts and a necessary bound. No per-image features are public."""
    within = 100 * math.comb(n // 100, 2)   # balanced validation split
    total = math.comb(n, 2)
    between = total - within
    check((stats["intra_pairs"], stats["inter_pairs"]) == (within, between), "pair counts")
    a, u = stats["alignment"], stats["uniformity"]
    di, de = stats["intra_cos"], stats["inter_cos"]
    mean_d = (di * within + de * between) / total
    lower = -4 * mean_d                  # log E[exp(-4d)] >= -4 E[d]
    check(0 <= a <= 4 and 0 <= di <= 2 and 0 < de <= 2, "distances")
    check(lower - 1e-12 <= u <= 0, "uniformity bound")
    # Counterfactual: add n diagonal entries of 1 to the ordered-pair kernel.
    bias = math.log1p(math.expm1(-u) / n)
    print(f"  A={a:.8f}  view_cos={1-a/2:.8f}  U={u:.8f}  lower={lower:.8f}"
          f"  diagonal_bias={bias:+.8f}  within/between={di/de:.8f}")


def verify():
    summary = read_json(HERE / "summary.json")
    check((summary["packet"], summary["mode"], summary["owner"], summary["operator"])
          == ("cf_simclr", "trial", "07", "01"), "packet identity")
    check(sorted(row["id"] for row in summary["runs"]) == sorted(IDS), "run IDs")
    n = summary["manifest"]["datasets"]["cf"]["n_val"]
    check(n == 6000, "unexpected CIFAR split")
    curves, test, metrics = {}, {}, {}
    for row in summary["runs"]:
        run_id = row["id"]
        key = run_id.rsplit("_", 1)[1]
        folder = HERE / run_id
        run = read_json(folder / "run.json")
        check(run["id"] == run_id and not run["synthetic"] and run["seed"] == 42
              and run["n_val"] == row["n_val"] == n and run["n_classes"] == 100, run_id)
        for field in ("mode", "operator", "code_version", "manifest_sha256"):
            check(run[field] == summary[field], f"{run_id} {field}")
        table = rows(folder / "stats.csv")
        stats = {item["metric"]: float(item["value"]) for item in table}
        check(len(stats) == len(table), f"{run_id} duplicate metric")
        metrics[key] = row["metrics"]
        for field, value in metrics[key].items():
            check(stats.get(field) == value, f"{run_id} {field}")
        print(run_id)
        geometry(stats, n)
        if key == "raw":
            continue
        check(run["reference"] == IDS[0] and run["selection"] == "last", run_id)
        if key in ("r8", "r16"):
            adapter = run["lora"]
            check(adapter["rank"] == int(key[1:]) and adapter["target"] == "attn.qkv"
                  and adapter["scale"] == 1 and run["precision"] == "fp32"
                  and run["batch_size"] == 128 and run["lr"] == 0.0005, f"{run_id} LoRA")
        curve = rows(folder / "curve.csv")
        epochs = 30 if key == "lp" else 20
        check(run["epochs"] == epochs and [int(r["epoch"]) for r in curve]
              == list(range(1, epochs + 1)), f"{run_id} epochs")
        curves[key] = [correct(float(r["val_top1"]), n) for r in curve]
        check(float(curve[-1]["val_top1"]) == stats["top1"] == run["validation_top1"],
              f"{run_id} final accuracy")
        check(run["n_test"] == 6000, f"{run_id} test size")
        test[key] = correct(run["final_test"]["top1"], run["n_test"])
        print(f"  val={curves[key][-1]}  test={test[key]}  D={1-stats['paired_cos']:.8f}")
    for field in ("alignment", "uniformity", "intra_cos", "inter_cos", "norm_mean"):
        check(metrics["raw"][field] == metrics["lp"][field], f"frozen backbone: {field}")

    gaps = [y - x for x, y in zip(curves["r8"], curves["r16"])]
    print("Validation, r16 minus r8:", gaps)
    print(f"Positive epochs={sum(g > 0 for g in gaps)}  median={statistics.median(gaps):g}"
          f"  last={gaps[-1]} ({100*gaps[-1]/n:+.3f} pp)")
    for field in ("alignment", "uniformity", "intra_cos", "inter_cos"):
        print(f"  delta {field}={metrics['r16'][field]-metrics['r8'][field]:+.8f}")
    print(f"  delta D={metrics['r8']['paired_cos']-metrics['r16']['paired_cos']:+.8f}")

    # Rows = r8 correct/wrong, columns = r16 correct/wrong.
    both = test["r8"] - REGRESSED
    neither = 6000 - test["r8"] - CORRECTED
    check(min(both, neither, CORRECTED, REGRESSED) >= 0 and both + CORRECTED == test["r16"],
          "pair counts from PR #29 contradict final test marginals")
    cells = ((both, REGRESSED), (CORRECTED, neither))
    print("Test, based on 01's paired counts:", cells)
    print(f"  changed={(CORRECTED+REGRESSED)/6000:.2%}  net={test['r16']-test['r8']:+d}"
          f"  fixed among r8 errors={CORRECTED/(6000-test['r8']):.2%}"
          f"  lost among r8 correct={REGRESSED/test['r8']:.2%}")
    return gaps, cells


def plot(gaps, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, muted = "#142D43", "#425B71"
    gain, loss = "#00786E", "#BB4D20"
    fig, (ax, grid) = plt.subplots(1, 2, figsize=(12.6, 4.35), width_ratios=(1.95, 1))
    fig.subplots_adjust(left=.063, right=.985, top=.78, bottom=.19, wspace=.22)
    for x, title in ((.063, "A   Validation   /   Extra correct images per epoch"),
                     (.704, "B   Test   /   Paired outcomes")):
        fig.text(x, .895, title, color=ink, fontsize=14, weight="bold")
    epochs = range(1, len(gaps) + 1)
    ax.bar(epochs, gaps, width=.7, color=[gain if g > 0 else loss for g in gaps])
    ax.set(xlim=(.3, len(gaps)+.7), ylim=(-146, 164), xticks=list(epochs),
           yticks=[-120, -60, 0, 60, 120])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7EB")
    ax.axhline(0, color=muted, linewidth=.9)
    ax.tick_params(length=0, pad=5, labelsize=9, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, g in enumerate(gaps, 1):
        if g <= 0 or g == max(gaps):
            ax.text(i, g + (7 if g > 0 else -7), f"{g:+d}", color=gain if g > 0 else loss,
                    ha="center", va="bottom" if g > 0 else "top", weight="bold")
    ax.set_xlabel("Epoch   ·   r16 minus r8, 6,000 validation images", labelpad=13, color=muted)

    grid.set(xlim=(-.73, 2), ylim=(-.05, 2.42))
    grid.axis("off")
    for j, label in enumerate(("correct", "wrong")):
        grid.text(j+.5, 2.17, "r16 " + label, ha="center", color=muted)
        grid.text(-.07, 1.5-j, "r8 " + label, ha="right", va="center", color=muted)
    for i, row in enumerate(cells):
        for j, number in enumerate(row):
            color = ink if i == j else gain if i == 1 else loss
            bg = "#EDF2F6" if i == j else "#D9F2ED" if i == 1 else "#FCE8DF"
            grid.add_patch(Rectangle((j, 1-i), 1, 1, facecolor=bg, edgecolor="white", lw=3))
            grid.text(j+.5, 1.5-i, f"{number:,}", ha="center", va="center",
                      fontsize=18, color=color, weight="bold")
    grid.text(.5, -.22, f"{cells[1][0]} fixed  −  {cells[0][1]} lost  =  "
              f"{cells[1][0]-cells[0][1]:+d} net correct", transform=grid.transAxes,
              ha="center", color=muted, fontsize=10)
    fig.savefig(HERE / "stats.png", dpi=165, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="regenerate stats.png with Matplotlib")
    args = parser.parse_args()
    gaps, cells = verify()
    if args.plot:
        plot(gaps, cells)
