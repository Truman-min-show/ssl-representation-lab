"""Verify aggregate fixed-head diagnostics with the standard library; optionally draw a figure."""
import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RUNS = ("cf_simclr_lp", "cf_mae_lp")


def require(ok):
    if not ok:
        raise ValueError("check probe-axes.json and the original LP validation records")


def verified():
    doc = json.loads((HERE / "probe-axes.json").read_text(encoding="utf-8"))
    lp = json.loads(Path("audit/cf-lp.json").read_text(encoding="utf-8"))
    require(doc["split_sha256"] == lp["split_sha256"] and doc["selection"] == "last"
            and doc["purpose"] == "post_hoc_validation_only" and doc["dataset"] == "cf"
            and doc["operator"] == lp["operator"] == "01" and doc["fit_basis_on"] == "train"
            and doc["head"] == "fixed" and [x["id"] for x in doc["runs"]] == list(RUNS))
    for row in doc["runs"]:
        rid = row["id"]
        n, base = row["n_val"], row["correct"]
        controls = row["random_drop_correct"]
        require(n == lp["n_val"] == 6000 and row["n_train"] == 48000 and row["k"] == 10
                and base/n == lp[rid]["validation"]["top1"]
                and 0 <= row["train_feature_energy"] <= 1 and 0 <= row["train_class_score_energy"] <= 1
                and row["random_seed"] == 42 and len(controls) == 64
                and all(type(v) == int and 0 <= v <= n for v in controls))
        for key in ("keep", "drop"):
            r = row[key]
            require(all(type(v) == int and 0 <= v <= n for v in r.values()) and
                    r["correct"] == base + r["gained"] - r["lost"] and r["lost"] <= base
                    and r["gained"] <= n-base and r["gained"]+r["lost"] <= r["changed_predictions"]
                    and r["changed_predictions"] <= n-base+r["lost"])
    return doc["runs"]


def check_refits(original):
    """Check all aggregate changes against the independent frozen-head counts."""
    doc = json.loads((HERE / "probe-refit.json").read_text(encoding="utf-8"))
    fixed = json.loads((HERE / "probe-axes.json").read_text(encoding="utf-8"))
    require(all(doc[k] == fixed[k] for k in ("dataset", "purpose", "split_sha256", "operator",
                                              "selection", "fit_basis_on")))
    require(doc["epochs"] == 30 and doc["k"] == 10 and doc["seed"] == 42 and
            doc["batch_size"] == 128 and doc["preserve_train_mean"] is True and
            doc["lr"] == .001 and doc["optimizer"] == "AdamW" and
            doc["weight_decay"] == .01 and doc["precision"] == "fp32")
    for before, after in zip(original, doc["runs"], strict=True):
        require(after["id"] == before["id"] and before["n_train"] == after["n_train"]
                and before["n_val"] == after["n_val"] and
                abs(after["energy10"]-before["train_feature_energy"]) < 1e-10)
        rows = after["counts"]
        n = before["n_val"]
        require(set(rows) == {"full", "keep10", "drop10"})
        for key, rec in rows.items():
            prev = before["correct"] if key == "full" else before[key[:-2]]["correct"]
            require(rec["fixed_correct"] == prev and
                    0 <= rec["refit_train_correct"] <= before["n_train"] and
                    0 <= rec["refit_correct"] <= n and all(type(x) == int for x in rec.values()))
            for contrast, base in (("fixed", prev), ("full", rows["full"]["refit_correct"])):
                gain = rec["gained_vs_"+contrast]
                loss = rec["lost_vs_"+contrast]
                require(0 <= gain <= n-base and 0 <= loss <= base and
                        rec["refit_correct"] == base+gain-loss)
            if key == "full":
                require(rec["gained_vs_full"] == rec["lost_vs_full"] == 0)
        print(after["id"], "refit full/keep/drop",
              *(rows[k]["refit_correct"] for k in ("full", "keep10", "drop10")))


def draw(records, output):
    from matplotlib import use
    use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1, 1.93]})
    fig.subplots_adjust(left=.064, right=.986, top=.755, bottom=.158, wspace=.21)
    fig.text(.064, .919, "CIFAR-100   /   Fixed linear probes", fontsize=16, weight="bold", color="#172D47")
    panels = [(left, "Training variance in the top 10 PCs", ["Features", "Class score\ncontrasts"], 1.12, .25),
              (right, "Validation Top-1 with the original classifier", ["Full", "Keep only\ntop 10", "Remove\ntop 10",
                                                                        "Remove 10\nrandom axes"], .81, .2)]
    for ax, title, groups, top, step in panels:
        ax.set_title(title, fontsize=12.2, loc="left", pad=12, color="#172D47")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10.2, pad=6, colors="#344A60")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7ED", lw=.8)
        ax.set(xticks=range(len(groups)), xticklabels=groups, ylim=(0, top), xlim=(-.47, len(groups)-.53))
        ax.set_yticks([step * i for i in range(5)])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for d, name, color, dx in zip(records, ("SimCLR", "MAE"), ("#215788", "#CC5511"), (-.185, .185)):
            n = d["n_val"]
            ctrl = d["random_drop_correct"]
            xs = [j + dx for j in range(len(groups))]
            values = ([d["train_feature_energy"], d["train_class_score_energy"]] if ax is left else
                      [d["correct"]/n, d["keep"]["correct"]/n, d["drop"]["correct"]/n, median(ctrl)/n])
            ax.bar(xs, values, width=.328, color=color, label=name)
            for j, (x, y) in enumerate(zip(xs, values)):
                if ax is right and j == 3:
                    a, b = min(ctrl)/n, max(ctrl)/n
                    ax.errorbar([x], [y], yerr=[[y-a], [b-y]], lw=1.4, capsize=4, color="#172D47")
                    pad = b + .017
                else:
                    pad = y + .017*top
                ax.text(x, pad, f"{y:.2%}", ha="center", va="bottom", fontsize=9.7, color="#172D47")
    fig.legend(*left.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.982, .984),
               ncol=2, frameon=False, fontsize=11.5)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=180, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional output PNG, requires Matplotlib")
    args = parser.parse_args()
    result = verified()
    check_refits(result)
    for row in result:
        rand = row["random_drop_correct"]
        print(row["id"], "full/keep/drop", row["correct"], row["keep"]["correct"],
              row["drop"]["correct"], "of", row["n_val"], "controls min/median/max",
              min(rand), median(rand), max(rand))
    if args.out:
        if args.out.suffix.lower() != ".png":
            raise ValueError("expected a PNG")
        draw(result, args.out)
