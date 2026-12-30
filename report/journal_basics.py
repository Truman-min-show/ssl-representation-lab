"""Redraw Figs. 1–3, 5–6 and 9–10 from the 18 primary runs in audit/observed.csv."""
import csv

from matplotlib.ticker import NullLocator

from journal_style import BLACK, BLUE, GREY, ROOT, RUST, np, plt, save


MODELS = ("SimCLR", "MAE")
EPOCHS = (1, 5, 10, 15, 20, 25, 30)
METHODS = (
    ("lp", "LP", BLACK, "-", "o"),
    ("r8", "LoRA R8", BLUE, (0, (5, 2)), "s"),
    ("r16", "LoRA R16", RUST, (0, (4, 1.5, 1, 1.5)), "^"),
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def curve(run):
    table = rows(ROOT / run["evidence"] / "curve.csv")
    x = np.array([int(row["epoch"]) for row in table])
    if not np.array_equal(x, np.arange(1, int(run["epochs"]) + 1)):
        raise ValueError(run["id"])
    y = np.array([[float(row[k]) for row in table] for k in ("train_top1", "val_top1")])
    np.testing.assert_allclose(y[:, -1], [float(run[k]) for k in ("final_train_top1", "val_top1")])
    return x, 100 * y


def spectrum(folder, name="spectrum.csv"):
    table = rows(folder / name)
    k = np.array([int(r["k"]) for r in table])
    s = np.array([float(r["singular_value"]) for r in table])
    energy = np.array([float(r["cumulative_energy"]) for r in table])
    np.testing.assert_array_equal(k, np.arange(1, len(k) + 1))
    np.testing.assert_allclose(energy, np.cumsum(s**2) / np.sum(s**2), atol=1e-10)
    return k, s, 100 * energy


def panels(titles, height=3.85, top=.85, gap=.47):
    fig, axes = plt.subplots(2, 2, figsize=(6.45, height))
    fig.subplots_adjust(left=.096, right=.977, top=top, bottom=.122, hspace=gap, wspace=.24)
    for index, ax in enumerate(axes.flat):
        ax.set_title(f"({chr(97 + index)})  {titles[index % 2]}", pad=7)
    return fig, axes


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(handles), loc="upper center",
               bbox_to_anchor=(.5, 1), columnspacing=2, handlelength=3.2)


def training(runs, ds, number):
    fig, axes = panels(MODELS)
    for col, model in enumerate(MODELS):
        for order, (method, label, color, style, marker) in enumerate(METHODS):
            x, scores = curve(runs[f"{ds}_{model.lower()}_{method}"])
            for ax, y in zip(axes[:, col], scores):
                ax.plot(x, y, color=color, ls=style, lw=.95, label=label,
                        marker=marker, ms=3, mfc="white", mew=.75,
                        markevery=(order, 3), clip_on=False)
        for row, ax in enumerate(axes[:, col]):
            limit = 65 if ds == "im" and row == 1 else 100
            ax.set(xticks=EPOCHS, xlim=(.5, 30.5), ylim=(0, limit),
                   yticks=range(0, limit + 1, 10 if limit == 65 else 20))
        axes[1, col].set_xlabel("训练轮次")
    axes[0, 0].set_ylabel("训练准确率 / %")
    axes[1, 0].set_ylabel("验证准确率 / %")
    legend(fig, axes[0, 0])
    save(fig, number)


def distances(runs, ds, number):
    fig, axes = panels(MODELS)
    methods = ("raw", "lp", "r8", "r16")
    for col, model in enumerate(MODELS):
        records = [runs[f"{ds}_{model.lower()}_{m}"] for m in methods]
        for ax, metric, limit in zip(axes[:, col], ("cos", "l2"), (1, 50)):
            for group, label, offset, color, hatch in (
                ("intra", "类内距离", -.175, BLUE, None),
                ("inter", "类间距离", .175, "white", "////"),
            ):
                y = [float(r[f"{group}_{metric}"]) for r in records]
                ax.bar(np.arange(4) + offset, y, width=.32, color=color, label=label,
                       hatch=hatch, edgecolor=BLACK, linewidth=.6)
            ax.set_xticks(range(4), ["原始", "LP", "R8", "R16"])
            ax.tick_params(axis="x", length=0)
            ax.set(xlim=(-.58, 3.58), ylim=(0, limit), yticks=np.linspace(0, limit, 6))
    axes[0, 0].set_ylabel("平均余弦距离")
    axes[1, 0].set_ylabel("平均欧氏距离")
    legend(fig, axes[0, 0])
    save(fig, number)


def energy_axis(ax, xlabel="主成分数 k"):
    ax.set(xscale="log", xlim=(1, 768), ylim=(0, 104), yticks=range(0, 101, 20))
    ticks = (1, 3, 10, 30, 100, 300, 768)
    ax.set_xticks(ticks, labels=ticks)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel)


def spectra(runs, ds, number):
    fig, axes = panels(MODELS, height=4, gap=.66)
    for col, model in enumerate(MODELS):
        cumulative, singular = axes[:, col]
        for method, label, color, style, marker in METHODS + (("head", "LP 分类器权重", GREY, ":", None),):
            base = "lp" if method == "head" else method
            folder = ROOT / runs[f"{ds}_{model.lower()}_{base}"]["evidence"]
            k, s, energy = spectrum(folder, "head_spectrum.csv" if method == "head" else "spectrum.csv")
            if method == "lp":
                pristine = ROOT / runs[f"{ds}_{model.lower()}_raw"]["evidence"]
                np.testing.assert_array_equal(s, spectrum(pristine)[1])
                label = "原始 / LP"
            options = dict(color=color, ls=style, lw=.95)
            if method in ("r8", "r16"):
                options.update(marker=marker, ms=3.2, mfc="white", mew=.75)
                offset = 0 if method == "r8" else 1
                top_marks = [2, 4, 8, 16, 32, 64, 128, 256, 512]
                cumulative.plot(k, energy, label=label,
                                markevery=[v - 1 for v in top_marks[offset::2]], **options)
                singular.plot(k, s, markevery=(48 + 80 * offset, 160), **options)
            else:
                cumulative.plot(k, energy, label=label, **options)
                singular.plot(k, s, **options)
        energy_axis(cumulative, "保留的方向数 k")
        singular.set(yscale="log", xlim=(1, 779), ylim=(1e-6, 3e3),
                     xticks=(1, 128, 256, 384, 512, 640, 768),
                     yticks=(1e-6, 1e-4, 1e-2, 1, 1e2))
        singular.yaxis.set_minor_locator(NullLocator())
        singular.set_xlabel("奇异值序号 k")
    axes[0, 0].set_ylabel("累计能量占比 / %")
    axes[1, 0].set_ylabel("奇异值")
    legend(fig, axes[0, 0])
    save(fig, number)


def baselines(runs):
    fig, axes = panels(("CIFAR-100", "ImageNet-mini"), height=4, top=.928, gap=.63)
    for col, ds in enumerate(("cf", "im")):
        run = runs[f"{ds}_random"]
        base = ROOT / run["evidence"]
        x, (train, val) = curve(run)
        score, energy = axes[:, col]
        score.plot(x, train, color=BLACK, label="训练集")
        score.plot(x, val, color=BLUE, ls="--", label="验证集")
        score.set(xlabel="训练轮次", xticks=EPOCHS, xlim=(.5, 30.5),
                  ylim=(0, 104), yticks=range(0, 101, 20))
        score.legend(loc="center right", handlelength=2.3, borderpad=.25)
        energy_axis(energy)
        energy.axhline(90, color=GREY, ls=":", lw=.7)
        for path, label, color, style in (
            (base / "initial", "初始化", BLACK, "--"), (base, "第 30 轮", BLUE, "-")
        ):
            k, _, cum = spectrum(path)
            i = np.flatnonzero(cum >= 90)[0]
            energy.plot(k, cum, ls=style, color=color, label=f"{label}（{k[i]} 维）")
            energy.plot(k[i], cum[i], "o", color=color, ms=4, mec="white", mew=.55)
        energy.legend(loc="lower right", handlelength=1.65, borderpad=.05, fontsize=7.8)
    axes[0, 0].set_ylabel("Top-1 准确率 / %")
    axes[1, 0].set_ylabel("累计能量占比 / %")
    save(fig, "03")


def draw():
    runs = {r["id"]: r for r in rows(ROOT / "audit/observed.csv")}
    for ds, curves, bars, svd in (("cf", "01", "05", "09"), ("im", "02", "06", "10")):
        training(runs, ds, curves)
        distances(runs, ds, bars)
        spectra(runs, ds, svd)
    baselines(runs)


if __name__ == "__main__":
    draw()
