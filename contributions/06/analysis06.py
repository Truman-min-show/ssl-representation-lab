"""Recheck public MAE evidence and render the two-panel comparison."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
metrics = {r["id"]: r["metrics"] for r in summary["runs"]}
curves, ratios, manifests = {}, {}, set()
colors = ["#283952", "#7752a4", "#007c78", "#c14e20"]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")


def spectrum(path, e10, e50=None):
    k, s, w, c = np.loadtxt(path, delimiter=",", skiprows=1).T
    np.testing.assert_array_equal(k, np.arange(1, 769))
    assert np.all(s >= 0) and np.all(np.diff(s) <= 0) and np.all(np.diff(c) >= -1e-12)
    assert s[9] > s[0] * np.finfo(float).eps * 768
    assert not np.isclose(s[9], s[10], rtol=1e-9, atol=1e-12*s[0])
    energy = s**2 / (s @ s)
    cum = energy.cumsum()
    for a, b in [(w, energy), (c, cum), (e10, cum[9]), (cum[-1], 1)]:
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    if e50 is not None:
        np.testing.assert_allclose(e50, cum[49], atol=1e-10, rtol=0)
    print(path.parent.name, path.name, "E10 E50 k90", cum[9], cum[49], np.searchsorted(cum, .9)+1)
    return cum


for key, label, color, epochs in zip(["raw", "lp", "r8", "r16"],
                                    ["Raw / LP", "LP", "LoRA r8", "LoRA r16"],
                                    colors, [0, 30, 20, 20]):
    name = "im_mae_" + key
    folder = root / name
    run = json.loads((folder / "run.json").read_text(encoding="utf8"))
    assert run["id"] == name and run["n_val"] == 10000 and run["feature_dim"] == 768
    m = metrics[name]
    manifests.add(run["manifest_sha256"])
    assert run["operator"] == "01" and not run["synthetic"]
    assert run["seed"] == 42 and run["precision"] == "fp32"
    assert run["code_version"] == summary["code_version"]
    with (folder / "stats.csv").open(encoding="utf8") as f:
        stats = {row["metric"]: float(row["value"]) for row in csv.DictReader(f)}
    assert stats["intra_pairs"] == 1000*10*9//2
    assert stats["inter_pairs"] == 10000*9999//2 - stats["intra_pairs"]
    for field, value in m.items():
        if value is not None:
            np.testing.assert_allclose(stats[field], value, rtol=0, atol=1e-10)
    ratios[key] = [stats["intra_"+t]/stats["inter_"+t] for t in ("cos", "l2")]
    print(key, "intra/inter", ratios[key])
    cum = spectrum(folder / "spectrum.csv", m["feat_e10"], m["feat_e50"])
    if key == "raw":
        original = cum
    if key == "lp":
        np.testing.assert_allclose(cum, original, atol=1e-10, rtol=0)
        head = spectrum(folder / "head_spectrum.csv", m["head_e10"])
        left.plot(np.arange(1,769), 100*head, "--", label="LP head", color=color)
    else:
        left.plot(np.arange(1,769), 100*cum, label=label, color=color)
    if epochs:
        e, train, val = np.loadtxt(folder / "curve.csv", delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(e, np.arange(1, epochs+1))
        assert run["epochs"] == epochs and run["n_test"] == 10000
        assert val[-1] == m["top1"] and run["selection"] == "last"
        assert train[-1] == run["last_train_top1"] and val[-1] == run["validation_top1"]
        assert np.all((train >= 0) & (train <= 1) & (val >= 0) & (val <= 1))
        if key.startswith("r"):
            assert run["lora"]["rank"] == int(key[1:])
            assert run["lora"]["target"] == "attn.qkv" and run["lora"]["scale"] == 1
            assert run["parameters"]["backbone_trainable"] == 12*3072*int(key[1:])
            curves[key] = val
        assert 0 <= m["overlap10"] <= 1
        print(key, "peak, final, test, D, overlap", val.argmax()+1, max(val), val[-1],
              run["final_test"]["top1"], 1-m["paired_cos"], m["overlap10"])
        right.plot(e, val*100, color=color, label=label)
        right.scatter(e[-1], val[-1]*100, color=color, s=25)
        if key.startswith("r"):
            right.scatter(e[val.argmax()], max(val)*100, edgecolor=color, facecolor="white", zorder=3)

left.set(xscale="log", xlabel="Number of components (k)", ylabel="Cumulative energy (%)", ylim=(0,103))
left.set_xticks([1,10,50,200,768], ["1","10","50","200","768"])
right.set(xlabel="Epoch", ylabel="Validation Top-1 (%)")
for ax, title in zip([left,right], ["A   Singular-value spectra", "B   Validation trajectories"]):
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.savefig(root / "spectrum.png", dpi=180)

assert len(manifests) == 1
gap = 100 * (curves["r16"] - curves["r8"])
print("r16 wins, ties, r8 wins", sum(gap > 0), sum(gap == 0), sum(gap < 0))
print("trailing means (pp)", [(n, round(gap[-n:].mean(), 3)) for n in (1,3,5,10,20)])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6,1]})
ax.bar(range(1,21), gap, color=np.where(gap > 0, colors[3], colors[2]))
ax.axhline(0, lw=.9, color=colors[0])
ax.set(xticks=[1,5,10,15,20], xlabel="Epoch", ylabel="Validation Top-1 difference (pp)",
       ylim=(-1.48,1.2))
for i in (gap.argmin(),gap.argmax()):
    ax.text(i+1, gap[i]+np.sign(gap[i])*.14, f"{gap[i]:+.2f}", ha="center", va="center")
ax.set_title("A   Rank 16 minus rank 8", loc="left", weight="bold")
for i, key in enumerate(("raw","r8","r16")):
    for j, val in enumerate(ratios[key]):
        x = j + (i-1)*.24
        bx.bar(x,val,width=.22,color=colors[[0,2,3][i]],label=["Raw / LP","r8","r16"][i] if j==0 else None)
        bx.text(x,val+.02,f"{val:.3f}",ha="center",fontsize=8)
np.testing.assert_allclose(ratios["raw"],ratios["lp"],rtol=0,atol=1e-10)
bx.set_xticks([0,1],["Cosine","Euclidean"])
bx.set(ylim=(0,1.08), ylabel="Within / between class distance")
bx.legend(ncol=3,frameon=False,fontsize=8,columnspacing=.8,loc="upper center")
bx.set_title("B   Class separation", loc="left",weight="bold")
for a in (ax,bx):
    a.spines[["top","right"]].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis="y",alpha=.2)
fig.savefig(root / "curve.png",dpi=180)
