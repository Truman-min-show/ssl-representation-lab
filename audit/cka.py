"""Same-image comparisons for the sealed CIFAR validation archives. CPU only.

Use authorized local files. Emit only aggregate counts and kernel statistics.
The class-preserving permutation expectation is exact, not Monte Carlo.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(path):
    require(path.is_file() and not path.is_symlink(), path.name)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def squared(x):
    return float(np.einsum("ij,ij->", x, x))


def products(x, y):
    """Return the cross and two self Hilbert-Schmidt products up to a common factor."""
    a, b, c = (squared(z) for z in (x.T @ y, x.T @ x, y.T @ y))
    require(b > 0 and c > 0, "constant features")
    # Independently use dot products between images in blocks (including diagonals).
    gram = np.zeros(3)
    for i in range(0, len(x), 256):
        k, l = x[i:i+256] @ x.T, y[i:i+256] @ y.T
        gram += (np.einsum("ij,ij->", k, l), squared(k), squared(l))
    require(np.allclose(gram, (a, b, c), rtol=1e-10, atol=1e-12), "Gram identity")
    return a, b, c


def compare(x, y, labels):
    """Global linear CKA, its within-class shuffle expectation, and residual CKA."""
    x, y = x-x.mean(0), y-y.mean(0)
    _, pos, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    require(len(x) == len(y) == len(pos) and sizes.min() >= 2, "unpaired labels")
    groups = [np.flatnonzero(pos == i) for i in range(len(sizes))]
    mx = np.array([x[i].mean(0) for i in groups])
    my = np.array([y[i].mean(0) for i in groups])
    rx, ry = x-mx[pos], y-my[pos]
    # Within each class the permutation is uniform and independent of other classes.
    # Its residual cross-product has mean zero and this expected squared norm.
    noise = sum(squared(rx[i])*squared(ry[i])/(len(i)-1) for i in groups)
    mean_term = squared((mx.T*sizes) @ my)
    a, b, c = products(x, y)
    u, v, w = products(rx, ry)
    den, within_den = (b*c)**.5, (v*w)**.5
    out = dict(cka=a/den, matched_class_null=(mean_term+noise)/den,
               residual_cka=u/within_den, residual_null=noise/within_den)
    require(all(-1e-12 <= value <= 1+1e-12 for value in out.values()), "CKA range")
    return dict(out, xy=a, xx=b, yy=c, rxry=u, rxrx=v, ryry=w,
                centroid_term=mean_term, residual_expectation=noise)


def self_test():
    # Exhaust all 3! x 3! within-class permutations in a toy case.
    g = np.random.default_rng(42)
    x, y = g.normal(size=(6, 3)), g.normal(size=(6, 4))
    labels = np.repeat([0, 1], 3)
    full = compare(x, y, labels)
    results = [compare(x, y[list(i+j)], labels)
               for i in itertools.permutations(range(3))
               for j in itertools.permutations(range(3, 6))]
    for k, target in (("cka", "matched_class_null"), ("residual_cka", "residual_null")):
        require(abs(np.mean([r[k] for r in results])-full[target]) < 1e-12, k)
    q, _ = np.linalg.qr(g.normal(size=(3, 3)))
    transformed = compare(x, x @ q * 4 + 3, labels)
    for k in ("cka", "residual_cka"):
        require(abs(transformed[k]-1.) < 1e-12, k)


def load(folder, method, ids, labels):
    rid = folder.name+"_"+method
    base = folder/rid
    require(not base.is_symlink(), rid)
    seal = read(base/"complete.json")
    for name in ("run.json", "features.npz", "binding.json", "predictions.npz"):
        if method == "raw" and name == "predictions.npz":
            continue
        require(digest(base/name) == seal["files"][name], name)
    require(seal["binding"] == read(base/"binding.json"), rid)
    meta = read(base/"run.json")
    require(meta["id"] == rid and meta["mode"] == "trial" and meta["operator"] == "01"
            and meta["lock_sha256"][:16] == folder.parent.name and meta["seed"] == 42
            and meta["n_val"] == 6000 and not meta["synthetic"], rid)
    with np.load(base/"features.npz", allow_pickle=False) as d:
        require(np.array_equal(d["ids"], ids) and np.array_equal(d["labels"], labels), rid)
        f = d["features"].astype(np.float64)
    require(f.shape == (6000, 768) and np.isfinite(f).all(), rid)
    if method == "raw":
        return f, None, meta["lock_sha256"]
    require(meta["selection"] == "last" and meta["epochs"] == (30 if method == "lp" else 20),
            "not final")
    with np.load(base/"predictions.npz", allow_pickle=False) as d:
        require(np.array_equal(d["ids"], ids), rid)
        p, classes = d["probabilities"], d["class_ids"]
    require(np.array_equal(np.sort(classes), np.arange(100)) and p.shape == (6000, 100)
            and p.min() >= 0 and p.max() <= 1 and np.allclose(p.sum(1), 1, atol=1e-5), rid)
    pred = classes[p.argmax(1)]
    require(abs((pred == labels).mean()-meta["validation_top1"]) < 1e-12, rid)
    return f, pred, meta["lock_sha256"]


def evaluate(index, sources):
    split = digest(index)
    require(split == read(Path("config/sources.json"))["cf"]["split_sha256"], "split")
    ids, y, _ = zip(*read(index)["splits"]["val"])
    y = np.array(y)
    require(len(ids) == len(set(ids)) == 6000 and
            np.array_equal(np.bincount(y), np.full(100, 60)), "validation")
    require([f.name for f in sources] == ["cf_simclr", "cf_mae"], "packet order")
    runs, manifests = {}, {}
    for method in ("lp", "r8", "r16"):
        batch = [load(f, method, ids, y) for f in sources]
        for f, (z, _, sha) in zip(sources, batch):
            require(manifests.setdefault(f.name, sha) == sha, "manifest")
            if method == "lp":
                raw, _, raw_sha = load(f, "raw", ids, y)
                require(raw_sha == sha and np.array_equal(z, raw), "LP and raw differ")
        (x, p, _), (v, q, _) = batch
        a, b = p == y, q == y
        delta = np.bincount(y[b], minlength=100)-np.bincount(y[a], minlength=100)
        number = lambda z: int(np.count_nonzero(z))
        paired = dict(both=number(a & b), simclr_only=number(a & ~b), mae_only=number(~a & b),
                      neither=number(~a & ~b), both_wrong_same=number((p == q) & ~a),
                      same_prediction=number(p == q), classes_simclr=number(delta < 0),
                      classes_tied=number(delta == 0), classes_mae=number(delta > 0))
        runs[method] = dict(counts=paired, geometry=compare(x, v, y))
    return dict(operator="01", split_sha256=split, manifests=manifests, n_val=6000,
                classes=100, per_class=60, purpose="post_hoc_validation_only",
                features="CLS, centered without unit normalization", raw_equals_lp=True, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    for arg in ("index", "simclr", "mae"):
        parser.add_argument("--"+arg, type=Path)
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("36 exact permutations, Gram identity and invariance tests passed.")
    else:
        if not all((args.index, args.simclr, args.mae)):
            parser.error("provide --index, --simclr and --mae, or use --self-test")
        result = evaluate(args.index, (args.simclr, args.mae))
        print(json.dumps(result, indent=2, allow_nan=False))
