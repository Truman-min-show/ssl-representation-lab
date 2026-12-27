"""Deterministic exploratory figures; no private IDs or source images exported."""
from pathlib import Path
import colorsys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def spectrum_plot(spec, path, title):
    s, _, energy, cumulative = spec
    k = np.arange(1, len(s)+1)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
    ax[0].plot(k, s, color="#245d83")
    ax[0].set(xlabel="Singular index", ylabel="Singular value", title=title)
    ax[1].plot(k, cumulative, color="#c4623c")
    for cut in (10, 50):
        if cut <= len(k):
            ax[1].scatter(cut, cumulative[cut-1], color="#c4623c")
            ax[1].annotate(f"E{cut}={cumulative[cut-1]:.3f}",
                           (cut, cumulative[cut-1]), xytext=(5,-12),
                           textcoords="offset points", fontsize=8)
    ax[1].set(xlabel="Rank", ylabel="Cumulative squared energy", ylim=(0, 1.06))
    for a in ax:
        a.grid(alpha=.2)
    _save(fig, path)


def stats_plot(metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    for ax, key, ylabel in zip(axes, ("l2", "cos"), ("Euclidean distance", "Cosine distance")):
        bars = ax.bar(["Within class", "Between classes"],
                      [metrics[f"intra_{key}"], metrics[f"inter_{key}"]],
                      color=["#397b9e","#de9164"])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(1e-8, max(b.get_height() for b in bars)*1.2))
        ax.grid(axis="y", alpha=.2)
    _save(fig, path)


def _scatter(coords, labels, path, title):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    labels = np.asarray(labels)
    categories = np.unique(labels)
    # The same integer category always maps to the same color, even across runs.
    for label in categories:
        hue = (int(label)*0.618033988749895) % 1
        ax.scatter(*coords[labels == label].T, s=10, alpha=.72,
                   color=[colorsys.hsv_to_rgb(hue, .7, .8)], label=str(label))
    ax.set(title=f"{title} | {len(labels)} samples, {len(categories)} classes",
           xlabel="Component 1", ylabel="Component 2")
    if len(categories) <= 12:
        ax.legend(title="Class ID", fontsize=7, loc="best", ncol=2)
    else:
        ax.text(.01, -.16, "Fixed class-ID colors; high class counts can share similar hues",
                transform=ax.transAxes, fontsize=8)
    _save(fig, path)


def tsne_coords(x, seed=42, perplexity=30):
    from sklearn.manifold import TSNE
    if not 0 < perplexity < len(x):
        raise ValueError("plot sample size incompatible with perplexity")
    return TSNE(n_components=2, perplexity=perplexity, random_state=seed,
                init="pca", learning_rate="auto").fit_transform(x)


def embedding_plots(x, y, out, config):
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("Install umap-learn; no alternative embedding substituted") from exc
    out = Path(out)
    seed = int(config.get("seed", 42))
    perplexity = float(config.get("tsne_perplexity", 30))
    neighbors = int(config.get("umap_neighbors", 15))
    if len(x) <= perplexity or not 2 <= neighbors < len(x):
        raise ValueError("plot sample size incompatible with perplexity/neighbors")
    if x.shape[1] < 2:
        raise ValueError("embedding requires >=2 dimensions")
    # Fixed settings, raw CLS, independent fits; no common coordinate interpretation.
    tsne = tsne_coords(x, seed, perplexity)
    umap = UMAP(n_components=2, n_neighbors=neighbors,
                min_dist=float(config.get("umap_min_dist", .1)),
                metric="euclidean", random_state=seed, n_jobs=1).fit_transform(x)
    _scatter(tsne, y, out/"tsne.png", "t-SNE")
    _scatter(umap, y, out/"umap.png", "UMAP")
