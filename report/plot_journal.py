"""Rebuild the quantitative figures for the report from the public results.

Run python report/plot_journal.py in the project root. No model or image input.
"""
import sys
from pathlib import Path

from journal_style import BLACK, BLUE, GREY, ROOT, np, plt, save
from journal_basics import curve, draw, rows

if Path.cwd().resolve() != ROOT:
    raise SystemExit("请在仓库根目录运行 python report/plot_journal.py")
sys.path.insert(0, str(ROOT))
from audit import plot_cka, plot_probe, plot_resolution, verify_repetition


def pair(a, b, *, height=2.6, widths=(1, 1), top=.84, bottom=.2, gap=.34, left=.088):
    fig, axes = plt.subplots(1, 2, figsize=(6.45, height), width_ratios=widths)
    fig.subplots_adjust(left=left, right=.976, top=top, bottom=bottom, wspace=gap)
    for label, ax in zip((f"(a)  {a}", f"(b)  {b}"), axes):
        ax.set_title(label, pad=7)
    return fig, *axes


def probe():
    runs = plot_probe.verified()
    plot_probe.check_refits(runs)
    fig, a, b = pair("前十个主成分的方差解释率", "固定线性分类器的验证结果",
                     widths=(.85, 1.35), height=2.77, top=.75, bottom=.185)
    for i, (r, name) in enumerate(zip(runs, ["SimCLR", "MAE"])):
        shift = -.17 if i == 0 else .17
        options = dict(width=.3, facecolor=BLUE if i == 0 else "white",
                       edgecolor=BLACK, hatch=None if i == 0 else "////", lw=.6)
        a.bar(np.arange(2)+shift, [100*r[k] for k in
              ("train_feature_energy", "train_class_score_energy")], label=name, **options)
        random = np.array(r["random_drop_correct"]) * 100 / r["n_val"]
        center = np.median(random)
        ys = [100*x/r["n_val"] for x in (r["correct"], r["keep"]["correct"], r["drop"]["correct"])]
        b.bar(np.arange(4)+shift, ys+[center], **options)
        b.errorbar(3+shift, center, yerr=[[center-random.min()], [random.max()-center]],
                   color=BLACK, capsize=2.7, lw=.85, capthick=.8)
    a.set(ylim=(0, 104), yticks=range(0, 101, 20), ylabel="解释率 / %")
    a.set_xticks([0, 1], ["特征", "类别分数差异"])
    b.set(ylim=(0, 80), yticks=range(0, 81, 20), ylabel="准确率 / %")
    b.set_xticks(range(4), ["完整特征", "仅留前十维", "移除前十维", "随机移除\n十维"])
    for ax in (a, b):
        ax.tick_params(axis="x", length=0, pad=5)
        ax.margins(x=.08)
    fig.legend(loc="upper center", ncol=2, columnspacing=2.3)
    save(fig, "11")


def agreement():
    records = list(plot_cka.verify().values())
    fig, a, b = pair("两模型的分类结果", "跨模型表征相似性",
                     height=2.54, widths=(1.27, 1), top=.82, bottom=.31, gap=.32)
    labels = ["LP", "R8", "R16"]
    y = np.arange(3)
    start = np.zeros(3)
    for field, name, fill, pattern in (
        ("both", "均正确", "#d4e1ec", None),
        ("simclr_only", "仅 SimCLR 正确", "white", "////"),
        ("mae_only", "仅 MAE 正确", BLUE, None),
        ("neither", "均错误", "white", None),
    ):
        counts = np.array([r["counts"][field] for r in records])
        a.barh(y, counts, height=.52, left=start, color=fill, hatch=pattern,
               edgecolor=BLACK, lw=.55, label=name)
        start += counts
    np.testing.assert_array_equal(start, [6000]*3)
    a.set(ylim=(2.53, -.53), xlim=(0, 6000), xticks=range(0, 6001, 1500),
          xlabel="验证图像数")
    a.set_yticks(y, labels)
    a.tick_params(axis="y", length=0)
    a.legend(ncol=2, bbox_to_anchor=(.48, -.32), loc="upper center", columnspacing=1.15,
             handlelength=1.55, borderpad=0)
    obs, null = [[r["geometry"][key] for r in records] for key in ("cka", "matched_class_null")]
    b.vlines(y, null, obs, color=GREY, lw=.85)
    b.plot(y, obs, "o", color=BLUE, ms=5, label="按图像配对")
    b.plot(y, null, "o", color=BLACK, mfc="white", ms=5, mew=.9, label="类内置换期望")
    b.set(xlim=(-.5, 2.5), ylim=(0, .32), yticks=[0, .1, .2, .3], ylabel="线性 CKA")
    b.set_xticks(y, labels)
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.32), borderpad=0)
    save(fig, "12")


def validation_delta(runs, prefix, n):
    series = []
    for method in ("r8", "r16"):
        epoch, (_, val) = curve(runs[prefix+"_"+method])
        np.testing.assert_array_equal(epoch, np.arange(1, 21))
        np.testing.assert_allclose(val*n/100, np.rint(val*n/100), atol=1e-8)
        series.append(np.rint(val*n/100).astype(int))
    return epoch, series[1] - series[0]


def ranks(runs):
    fig, a, b = pair("逐轮验证准确率差", "类内与类间平均距离之比",
                     widths=(1.38, 1), height=2.53)
    epoch, diff = validation_delta(runs, "im_mae", 10000)
    a.axhline(0, c=GREY, lw=.6)
    a.bar(epoch, diff/100, width=.66, color=BLUE, edgecolor=BLACK, linewidth=.4)
    a.set(xlim=(.3, 20.7), xticks=[1, 5, 10, 15, 20], xlabel="训练轮次",
          ylabel="R16 与 R8 之差 / 百分点")
    for j, (key, label, marker) in enumerate([("cos", "余弦距离", "o"), ("l2", "欧氏距离", "s")]):
        group = [runs["im_mae_"+m] for m in ["raw", "lp", "r8", "r16"]]
        ratio = [float(g["intra_"+key])/float(g["inter_"+key]) for g in group]
        b.plot(np.arange(4)+(.06 if j else -.06), ratio, marker, ms=4.6, color=BLACK if j else BLUE,
               mfc="white" if j else BLUE, label=label)
    b.set_xticks(range(4), ["原始", "LP", "R8", "R16"])
    b.set(xlim=(-.5, 3.5), ylim=(.55, 1.02), yticks=[.6, .7, .8, .9, 1.0], ylabel="距离比")
    b.legend(loc="upper center", ncol=2, handlelength=.8, columnspacing=1.1)
    save(fig, "13")

    fig, a, b = pair("验证集正确分类数之差", "测试集分类结果配对",
                     height=2.45, widths=(1.45, 1), gap=.19, left=.105)
    epoch, diff = validation_delta(runs, "cf_simclr", 6000)
    a.axhline(0, c=GREY, lw=.7)
    a.vlines(epoch, 0, diff, color=BLUE, lw=.9)
    a.plot(epoch, diff, "o", color=BLUE, ms=3.5)
    a.set(xlim=(.3, 20.7), xticks=[1, 5, 10, 15, 20], xlabel="训练轮次",
          ylim=(-150, 150), yticks=[-120, -60, 0, 60, 120], ylabel="R16 与 R8 之差 / 张")
    record, = [r for r in rows(ROOT / "audit/test-pairs.csv") if r["packet"] == "cf_simclr"]
    matrix = [[int(record[k]) for k in pair] for pair in
              [("both_correct", "r8_only"), ("r16_only", "both_wrong")]]
    if np.sum(matrix) != int(record["n_test"]):
        raise ValueError("test pair count")
    b.set_axis_off()
    b.set(xlim=(0, 3), ylim=(0, 3.2))
    b.hlines([.27, 1.96, 2.81], 0, 3, color=BLACK, lw=[.85, .55, .85])
    for col, label in enumerate(["图像数", "R16 正确", "R16 错误"]):
        b.text(.5+col, 2.39, label, ha="center", va="center", fontsize=8.25)
    for line, label in enumerate(["R8 正确", "R8 错误"]):
        b.text(.5, 1.53-line*.84, label, ha="center", va="center", fontsize=8.25)
        for col, count in enumerate(matrix[line]):
            b.text(1.5+col, 1.53-line*.84, f"{count:,}", fontsize=10, ha="center", va="center")
    save(fig, "14")


def resolution():
    measures = plot_resolution.validate()
    fig, a, b = pair("均匀性指标之差", "类内外余弦距离比之差",
                     height=2.26, top=.81, bottom=.23, left=.214, gap=.22)
    for ax, key, label, extent, ticks in (
        (a, "uniformity", r"$\Delta U$", (-.21, .39), [-.2, -.1, 0, .1, .2, .3]),
        (b, "ratio_cos", r"$\Delta R$", (-.043, .117), [-.04, 0, .04, .08]),
    ):
        ax.spines["left"].set_visible(False)
        ax.axhline(.5, color=GREY, ls="--", lw=.55)
        ax.axvline(0, color=BLACK, lw=.7)
        ax.set(xlim=extent, xticks=ticks, ylim=(-.48, 2.48), xlabel=label+"  (MAE − SimCLR)")
        for i, (y, v) in enumerate(zip([2, 1, 0], measures[key])):
            ax.hlines(y, min(0, v), max(0, v), color=BLUE, lw=1)
            ax.plot(v, y, "s" if i == 2 else "o", color=BLUE if i != 2 else BLACK,
                    mfc="white" if i == 2 else BLUE, ms=4.5)
        ax.tick_params(axis="y", length=0)
    a.set_yticks([2, 1, 0], ["ImageNet-mini 原图", "ImageNet-mini 重采样", "CIFAR-100"])
    b.set_yticks([])
    save(fig, "15")


def collaboration():
    # Counts use Beijing dates and include PRs merged into main up to the report cutoff.
    from datetime import date, timedelta
    daily = rows(ROOT / "report/team_daily.csv")
    dates = [date.fromisoformat(r["date_utc8"]) for r in daily]
    x = np.arange(len(dates))
    people = [int(r["contributors_to_date"]) for r in daily]
    changes = [int(r["merged_prs"]) for r in daily]
    if (not dates or dates != [dates[0]+timedelta(days=i) for i in range(len(dates))]
            or people != sorted(people) or people[-1] != 11
            or any(not 0 <= total-prev <= count for total, prev, count in
                   zip(people, [0]+people[:-1], changes))):
        raise ValueError("team statistics")
    fig, a, b = pair("累计参与人数", "每日合并请求数", height=2.48, gap=.28)
    a.plot(x, people, drawstyle="steps-post", color=BLUE, lw=1.05,
           marker="o", ms=3.7, mfc="white", mew=.8)
    a.set(ylim=(0, 12), yticks=[0, 2, 4, 6, 8, 10, 12], ylabel="人数")
    b.bar(x, changes, width=.61, color="#cedce7", edgecolor=BLACK, lw=.6)
    ymax = 4*((max(changes)+3)//4)
    b.set(ylim=(0, ymax+1), yticks=range(0, ymax+1, 4), ylabel="合并请求数")
    for ax in (a, b):
        ax.set(xticks=x, xticklabels=[d.day for d in dates], xlim=(-.55, len(x)-.45),
               xlabel=f"{dates[0].year} 年 {dates[0].month} 月（日）")
    save(fig, "B1")


def repetition():
    fig, grid = plt.subplots(2, 2, figsize=(6.45, 3.68))
    fig.subplots_adjust(left=.093, right=.98, bottom=.116, top=.856, wspace=.26, hspace=.38)
    x = np.arange(1, 31)
    for col, (ds, name) in enumerate((("cf", "CIFAR-100"), ("im", "ImageNet-mini"))):
        reference, repeat = verify_repetition.verify(ds)
        for row, (key, label) in enumerate((("train", "训练"), ("val", "验证"))):
            ax = grid[row, col]
            for j, (data, kind, color, style, mark) in enumerate((
                    (reference, "主实验", BLACK, "-", "o"), (repeat, "重复实验", BLUE, "--", "s"))):
                ax.plot(x, np.array(data[key])*100, color=color, ls=style, marker=mark,
                        markevery=(j, 3), ms=3, mew=.7, mfc="white", label=kind)
            ax.set(xticks=[1, 5, 10, 15, 20, 25, 30], xlim=(.6, 30.4),
                   ylabel=label+"准确率 / %")
            ax.set_title(f"({chr(97+row*2+col)})  {name}", pad=4)
            if row:
                ax.set_xlabel("训练轮次")
                limit, step = (40, 10) if ds=="cf" else (8, 2)
                ax.set(ylim=(0, limit*1.05), yticks=range(0, limit+1, step))
            else:
                ax.set(ylim=(0, 104), yticks=range(0, 101, 20))
    fig.legend(*grid[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center", columnspacing=2)
    save(fig, "C1")


if __name__ == "__main__":
    draw()
    probe()
    agreement()
    data = {r["id"]: r for r in rows(ROOT / "audit/observed.csv")}
    ranks(data)
    resolution()
    collaboration()
    repetition()
