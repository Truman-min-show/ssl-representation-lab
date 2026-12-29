"""09: shared validation-feature analysis. See docs/metrics.md for the input contract."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import numpy as np

KEYS = ("norm_mean intra_l2 inter_l2 intra_cos inter_cos alignment uniformity "
        "feat_e10 feat_e50 top1 auc f1 paired_cos overlap10 head_e10").split()


def matrix(x, name="features"):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError(f"{name}: expected nonempty finite matrix")
    return x


def ids(x):
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "USiu":
        raise ValueError("IDs must be 1-D strings or integers")
    x = x.astype(str)
    if any(not i for i in x) or len(set(x)) != len(x):
        raise ValueError("empty or duplicate ID")
    return x


def align(expected, actual, arr):
    """Strict set equality; missing/extra/duplicate IDs never silently intersect."""
    expected, actual = ids(expected), ids(actual)
    arr = np.asarray(arr)
    if len(arr) != len(actual) or set(expected) != set(actual):
        raise ValueError("missing/extra ID or inconsistent row count")
    index = {v: i for i, v in enumerate(actual)}
    return arr[[index[v] for v in expected]]


def unit(x):
    x = matrix(x)
    norm = np.linalg.norm(x, axis=1)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("zero/nonfinite norm: cosine undefined")
    return x / norm[:, None]


def alignment(a, b):
    a, b = unit(a), unit(b)
    if a.shape != b.shape:
        raise ValueError("view shape mismatch")
    return float(np.clip(np.mean(np.sum((a-b)**2, axis=1)), 0, 4))


def pair_stats(x, y, block=512):
    """Exact unordered sample pairs, excluding self; block x block scratch."""
    x = matrix(x)
    y = np.asarray(y)
    n = len(x)
    if y.shape != (n,) or n < 2 or not isinstance(block, int) or block <= 0:
        raise ValueError("invalid labels, sample count or block")
    z = unit(x)
    sqnorm = np.sum(x*x, axis=1)
    counts = np.zeros(2, dtype=np.int64)
    sums = np.zeros((2, 2), dtype=np.float64)  # intra/inter x l2/cos
    kernel = 0.0
    for i in range(0, n, block):
        a = slice(i, min(i+block, n))
        for j in range(i, n, block):
            b = slice(j, min(j+block, n))
            sim = np.clip(z[a] @ z[b].T, -1, 1)
            dist = np.sqrt(np.maximum(sqnorm[a, None]+sqnorm[None, b]-2*x[a]@x[b].T, 0))
            cos = 1-sim
            valid = np.ones(sim.shape, dtype=bool)
            if i == j:
                valid = np.triu(valid, k=1)
            same = y[a, None] == y[None, b]
            for k, mask in enumerate((valid & same, valid & ~same)):
                counts[k] += mask.sum()
                sums[k] += [dist[mask].sum(), cos[mask].sum()]
            kernel += np.exp(-4*cos[valid]).sum()
    if not counts.all():
        raise ValueError("both same-class and different-class pairs are required")
    total = n*(n-1)//2
    assert counts.sum() == total
    means = sums / counts[:, None]
    return dict(norm_mean=float(np.sqrt(sqnorm).mean()),
                intra_l2=float(means[0, 0]), inter_l2=float(means[1, 0]),
                intra_cos=float(means[0, 1]), inter_cos=float(means[1, 1]),
                uniformity=float(np.clip(np.log(kernel/total), -8, 0))), counts


def spectrum(x, center=True):
    x = matrix(x)
    if center:
        x = x-x.mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    scale = s[0]
    if scale == 0:
        raise ValueError("zero singular energy")
    energy = (s/scale)**2
    energy /= energy.sum()
    cumulative = np.clip(np.cumsum(energy), 0, 1)
    cumulative[-1] = 1.0
    return s, vt, energy, cumulative


def e_at(spec, k):
    return float(spec[3][min(k, len(spec[3]))-1])


def overlap(left, right, k=10):
    """Top-k right singular subspaces; do not define a basis at numerical rank < k."""
    bases = []
    for s, vt, *_ in (left, right):
        if len(s) < k or s[k-1] <= np.finfo(float).eps * max(vt.shape) * s[0]:
            raise ValueError(f"rank < {k}: overlap is not identifiable")
        # A tied singular value across the cutoff leaves the subspace ambiguous.
        if len(s) > k and np.isclose(s[k-1], s[k], rtol=1e-9, atol=1e-12*s[0]):
            raise ValueError("singular values tied at overlap cutoff")
        bases.append(vt[:k])
    if bases[0].shape != bases[1].shape:
        raise ValueError("feature spaces differ")
    return float(np.clip(np.linalg.norm(bases[0] @ bases[1].T, "fro")**2/k, 0, 1))


def paired_cosine(x, reference, output, block=512):
    """Save all sample-by-sample cosines as private float32 NPY (disk backed)."""
    z, r = unit(x), unit(reference)
    if z.shape != r.shape or block <= 0:
        raise ValueError("reference shape/block mismatch")
    n = len(z)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(output, mode="w+", dtype=np.float32, shape=(n, n))
    for i in range(0, n, block):
        for j in range(0, n, block):
            mm[i:i+block, j:j+block] = np.clip(z[i:i+block] @ r[j:j+block].T, -1, 1)
    mm.flush()
    del mm
    return float(np.clip(np.sum(z*r, axis=1).mean(), -1, 1))


def classification(y, probabilities, class_ids):
    from sklearn.metrics import f1_score, roc_auc_score
    y, classes = np.asarray(y), np.asarray(class_ids)
    p = matrix(probabilities, "probabilities")
    if classes.ndim != 1 or len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("invalid class_ids")
    if p.shape != (len(y), len(classes)) or set(y) != set(classes):
        raise ValueError("missing class or inconsistent class list")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("probabilities must be normalized, not logits")
    prediction = classes[p.argmax(1)]
    return dict(top1=float(np.mean(prediction == y)),
                auc=float(np.mean([roc_auc_score(y == c, p[:, i])
                                  for i, c in enumerate(classes)])),
                f1=float(f1_score(y, prediction, labels=classes, average="macro", zero_division=0)))


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_spectrum(path, spec):
    write_csv(path, ["k", "singular_value", "energy", "cumulative_energy"],
              zip(range(1, len(spec[0])+1), spec[0], spec[2], spec[3]))


def load_features(path):
    data = read_npz(Path(path)/"features.npz")
    i = ids(data["ids"])
    order = np.argsort(i, kind="stable")
    x, y = matrix(data["features"]), np.asarray(data["labels"])
    if len(i) != len(x) or y.shape != (len(i),) or y.dtype.kind not in "iu":
        raise ValueError("features/labels/IDs mismatch; labels must be integers")
    return i[order], x[order], y[order]


def analyze(run_dir, reference_dir, config):
    """Return metrics, evidence (repo-relative paths), retained. See docs/metrics.md."""
    from plots.visualize import embedding_plots, spectrum_plot, stats_plot
    run_dir = Path(run_dir)
    run_id, packet = config["run_id"], config["packet"]
    retained = config["retained"]
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", s) and s not in (".", "..")
               for s in (run_id, packet, retained)):
        raise ValueError("invalid run, packet or retained identifier")
    method = run_id.rsplit("_", 1)[-1]
    if method not in ("raw", "lp", "r8", "r16", "random"):
        raise ValueError("unknown run method")
    paired, trained = method in ("lp", "r8", "r16"), method != "raw"
    if paired != (reference_dir is not None):
        raise ValueError("paired runs require their matching raw reference only")
    root = Path(config["repo_root"])
    out = root/"evidence"/packet/run_id
    # Check input before publishing any evidence. run.json and curve.csv belong to 03.
    public_meta = run_dir/"run.json"
    if not public_meta.is_file() or (trained and not (run_dir/"curve.csv").is_file()):
        raise ValueError("03 must provide sanitized run.json and training curve.csv")
    run_metadata = json.loads(public_meta.read_text(encoding="utf-8"))
    if run_metadata.get("id") != run_id:
        raise ValueError("run.json id differs from config.run_id")
    i, x, y = load_features(run_dir)
    if x.shape[1] != config.get("feature_dim", 768):
        raise ValueError("feature dimension mismatch")
    if len(i) != config["n_val"]:
        raise ValueError("validation sample count differs from lock")
    if "validation_ids" in config:
        align(config["validation_ids"], i, y)
    met = dict.fromkeys(KEYS)
    block = int(config.get("block_size", 512))
    geometry, counts = pair_stats(x, y, block)
    met.update(geometry)
    a = read_npz(run_dir/"view1.npz")
    b = read_npz(run_dir/"view2.npz")
    av = align(i, a["ids"], a["features"])
    bv = align(i, b["ids"], b["features"])
    if av.shape != x.shape or bv.shape != x.shape:
        raise ValueError("dual views must match whole-image feature shape")
    met["alignment"] = alignment(av, bv)
    spec = spectrum(x)
    met.update(feat_e10=e_at(spec, 10), feat_e50=e_at(spec, 50))
    reference = None
    if paired:
        ri, rx, ry = load_features(reference_dir)
        expected_ref = run_id.rsplit("_", 1)[0]+"_raw"
        ref_meta = json.loads((Path(reference_dir)/"run.json").read_text(encoding="utf-8"))
        if ref_meta.get("id") != expected_ref:
            raise ValueError("reference must be same dataset and model raw run")
        reference = align(i, ri, rx)
        if not np.array_equal(align(i, ri, ry), y):
            raise ValueError("reference label mismatch")
        met["overlap10"] = overlap(spec, spectrum(reference))
    head = None
    if trained:
        pred = read_npz(run_dir/"predictions.npz")
        met.update(classification(y, align(i, pred["ids"], pred["probabilities"]),
                                  pred["class_ids"]))
    if method == "lp":
        weights = matrix(np.load(run_dir/"head.npy", allow_pickle=False), "head")
        if weights.shape != (len(pred["class_ids"]), x.shape[1]):
            raise ValueError("LP head must be C x D")
        head = spectrum(weights, center=False)
        met["head_e10"] = e_at(head, 10)
    # Plot IDs are explicitly fixed by 03, not chosen independently for each run.
    plot_ids = ids(config["plot_ids"])
    index = {v: j for j, v in enumerate(i)}
    if any(v not in index for v in plot_ids):
        raise ValueError("plot IDs missing from validation set")
    idx = np.array([index[v] for v in plot_ids], dtype=int)
    # Check dependency before writing results; never label another method UMAP.
    from umap import UMAP  # noqa: F401
    out.mkdir(parents=True, exist_ok=True)
    private = run_dir/"analysis_private"
    private.mkdir(parents=True, exist_ok=True)
    if paired:
        met["paired_cos"] = paired_cosine(x, reference, private/"paired_cosine.npy", block)
        np.save(private/"ordered_ids.npy", i, allow_pickle=False)
    write_csv(out/"stats.csv", ["metric", "value"],
              [(k, v) for k, v in met.items() if v is not None]+
              [("intra_pairs", counts[0]), ("inter_pairs", counts[1]),
               ("norm_std", float(np.linalg.norm(x, axis=1).std()))])
    write_spectrum(out/"spectrum.csv", spec)
    spectrum_plot(spec, private/"spectrum.png", "Centered features")
    stats_plot(met, private/"stats.png")
    embedding_plots(x[idx], y[idx], out, config)
    shutil.copyfile(public_meta, out/"run.json")
    names = ["stats.csv", "spectrum.csv", "tsne.png", "umap.png", "run.json"]
    if trained:
        shutil.copyfile(run_dir/"curve.csv", out/"curve.csv")
        names.append("curve.csv")
    if head is not None:
        write_spectrum(out/"head_spectrum.csv", head)
        spectrum_plot(head, private/"head_spectrum.png", "Uncentered LP head")
        names.append("head_spectrum.csv")
    # Remove only obsolete diagnostic PNGs from this run on a successful rerun.
    # Never delete or publish unrelated files from the shared evidence directory.
    for legacy in ("stats.png", "spectrum.png", "head_spectrum.png"):
        (out/legacy).unlink(missing_ok=True)
    if {p.name for p in out.glob("*.png")} != {"tsne.png", "umap.png"}:
        raise ValueError("public evidence must contain exactly tsne.png and umap.png")
    return dict(metrics=met, evidence=[(out/n).relative_to(root).as_posix() for n in names],
                retained=retained)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--reference-dir")
    p.add_argument("--config", required=True, help="JSON described in docs/metrics.md")
    args = p.parse_args()
    result = analyze(args.run_dir, args.reference_dir,
                     json.loads(Path(args.config).read_text(encoding="utf-8")))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
