"""Exploratory validation-only check for the two original CIFAR-100 linear probes.

Use the trusted training archive of the original operator only. The program reads
the final head, train features and validation artefacts. It never fits a model,
reads test outputs, chooses a checkpoint or modifies the experiment directory.
"""
import argparse
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(index, root):
    """Check the approved split and the operator's completed trial before reading tensors."""
    import numpy as np
    import torch

    rid = root.name
    require(rid in ("cf_simclr_lp", "cf_mae_lp"), "expected a CIFAR-100 LP run")
    expected = read(Path("config/sources.json"))["cf"]["split_sha256"]
    require(digest(index) == expected, "different split")
    seal = read(root / "complete.json")
    for name in ("run.json", "binding.json", "last.pt", "head.npy", "train_cache.npz",
                 "features.npz", "predictions.npz"):
        path = root / name
        require(path.is_file() and not path.is_symlink() and digest(path) == seal["files"][name],
                "failed archive verification: " + name)
    meta = read(root / "run.json")
    require(meta["id"] == rid and meta["mode"] == "trial" and meta["operator"] == "01"
            and meta["synthetic"] is False and meta["selection"] == "last"
            and meta["n_val"] == 6000 and meta["epochs"] == 30 and meta["seed"] == 42
            and meta["parameters"]["backbone_trainable"] == 0, "unexpected LP experiment")
    state = torch.load(root / "last.pt", map_location="cpu", weights_only=True)
    require(state["binding"] == seal["binding"] == read(root / "binding.json")
            and len(state["history"]) == 30 and state["history"][-1]["epoch"] == 30
            and state["history"][-1]["val_top1"] == meta["validation_top1"]
            and set(state["tensors"]) == {"head.weight", "head.bias"}, "unexpected checkpoint")
    w, b = [state["tensors"]["head."+s].numpy().astype(np.float64) for s in ("weight", "bias")]
    require(w.shape == (100, 768) and b.shape == (100,) and np.isfinite(b).all()
            and np.isfinite(w).all() and np.array_equal(w, np.load(root/"head.npy", allow_pickle=False)),
            "head mismatch")
    split = read(index)["splits"]

    def load(part, filename, n):
        ids, labels, _ = zip(*split[part])
        require(len(set(ids)) == len(ids) == n and
                np.array_equal(np.bincount(labels), np.full(100, n//100)), part)
        with np.load(root / filename, allow_pickle=False) as data:
            require(np.array_equal(data["ids"], ids) and np.array_equal(data["labels"], labels),
                    "misaligned split")
            x = np.asarray(data["features"], dtype=np.float64)
        require(x.shape == (n, 768) and np.isfinite(x).all(), "bad features")
        return x, np.array(labels), ids

    train, _, train_ids = load("train", "train_cache.npz", 48000)
    val, y, val_ids = load("val", "features.npz", 6000)
    require(set(train_ids).isdisjoint(val_ids), "split overlap")
    with np.load(root / "predictions.npz", allow_pickle=False) as pred:
        require(np.array_equal(pred["ids"], val_ids) and
                np.array_equal(np.sort(pred["class_ids"]), np.arange(100)), "prediction alignment")
        ref = pred["class_ids"][pred["probabilities"].argmax(1)]
    require((ref == y).mean() == meta["validation_top1"], "saved Top-1 mismatch")
    return train, val, y, w, b, ref


def measure(train, val, y, w, b, ref, k=10, repeats=64):
    """Hold the trained head and training mean fixed, change only centered coordinates."""
    import numpy as np

    mu = train.mean(0)
    x = train - mu
    v = val - mu
    # Exact training scatter; no validation rows participate in the choice of directions.
    a = x.T @ x
    spectrum, vec = np.linalg.eigh(a)
    require(spectrum[-k] - spectrum[-k-1] > 1e-11 * spectrum[-1], "ambiguous cutoff")
    basis = vec[:, -k:]
    logits = val @ w.T + b
    offset = mu @ w.T + b
    require(np.array_equal(logits.argmax(1), ref), "CPU replay differs from saved validation labels")
    base = ref == y

    def counts(altered):
        pred = altered.argmax(1)
        hit = pred == y
        return dict(correct=int(hit.sum()), changed_predictions=int((pred != ref).sum()),
                    gained=int((~base & hit).sum()), lost=int((base & ~hit).sum()))

    def part(q):
        return (v @ q) @ (w @ q).T

    delta = part(basis)
    keep, drop = offset + delta, logits - delta
    require(np.allclose(drop, offset + part(vec[:, :-k]), rtol=1e-10, atol=1e-10),
            "complement reconstruction")
    # Class-common logits cancel in argmax. The training eigenbasis makes the variance additive.
    wc = w - w.mean(axis=0)
    per_pc = spectrum * ((wc @ vec)**2).sum(0)
    denom = ((x @ wc.T)**2).sum()
    require(denom > 0 and np.isclose(denom, per_pc.sum(), rtol=1e-10, atol=0), "energy check")
    rng = np.random.default_rng(42)
    controls = []
    for _ in range(repeats):
        q, _ = np.linalg.qr(rng.standard_normal((len(mu), k)), mode="reduced")
        controls.append(counts(logits - part(q))["correct"])
    return dict(n_train=len(train), n_val=len(y), k=k, correct=int(base.sum()),
                train_feature_energy=float(spectrum[-k:].sum()/spectrum.sum()),
                train_class_score_energy=float(per_pc[-k:].sum()/denom),
                keep=counts(keep), drop=counts(drop), random_seed=42,
                random_drop_correct=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="approved cf.json")
    parser.add_argument("run", type=Path, help="trusted, sealed cf_mae_lp or cf_simclr_lp directory")
    args = parser.parse_args()
    record = measure(*inputs(args.index, args.run))
    print(json.dumps(dict(id=args.run.name, **record), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
