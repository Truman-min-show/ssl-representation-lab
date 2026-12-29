"""Consume 08's checked splits once, keeping IDs and labels alongside every feature."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

import assets
from .audit import require_clean_cf, summarize_cf
from .protocol import DATA, ROOT, load, require


@dataclass
class Inputs:
    train: object
    val: object
    test: object
    aug1: object
    aug2: object

    @property
    def classes(self):
        return len(self.val.classes)


def local_config(private, lock):
    im04 = private / "im04" / "imagenet-mini"
    return dict(lock, roots={"cf": private / "cf.tar.gz",
                             "im": im04 if (im04 / "images.tar").is_file() else private / "im"},
                paths={"mae": private / "mae.safetensors", "simclr": private / "simclr_base_25ep.pt"})


def verify_index(ds, index, expected):
    require(index["dataset"] == ds and index["seed"] == 42, "wrong dataset or split seed")
    classes, n = DATA[ds]
    require(len(index["classes"]) == len(set(index["classes"])) == classes, "invalid class list")
    splits = index["splits"]
    require(set(splits) == set(assets.SPLITS), "unexpected splits")
    seen = set()
    for split in assets.SPLITS:
        rows = splits[split]
        count = n * (8 if split == "train" else 1)
        require(Counter(r[1] for r in rows) == dict.fromkeys(range(classes), count),
                f"{ds}: incorrect {split} label counts")
        keys = [r[0] for r in rows]
        require(keys == sorted(keys) and len(set(keys)) == len(keys) and not seen.intersection(keys),
                "unordered, duplicate or cross-split IDs")
        seen.update(keys)
    if ds == "im":
        # im-mini-v1 selects unique file contents globally, before stratification.
        contents = {row[2] for rows in splits.values() for row in rows}
        require(len(contents) == len(seen), "repeated ImageNet file content, review the subset")
    digest = assets.digest(assets.encode(index))
    require(expected == {"split_sha256": digest, "n_val": len(splits["val"])},
            "index differs from the reviewed split")


def load_inputs(ds, private, lock, *, preview=False):
    """build_dataset rescans and hashes the actual files. Reuse that scan across views."""
    index_path = private / f"{ds}.json"
    index = load(index_path)
    verify_index(ds, index, lock["datasets"][ds])
    require(index_path.read_bytes() == assets.encode(index), "rebuild the canonical index via assets.py")
    cfg = local_config(private, lock)
    train = assets.build_dataset(ds, "train", "train", cfg)
    if ds == "cf":
        report = summarize_cf(index, train.buffers)
        if preview:
            print("CIFAR preview only. Cross-split RGB groups:", report["pixels"]["across"])
        else:
            require_clean_cf(report)

    def view(split, kind):
        return assets.Samples(cfg["roots"][ds], index, split, kind, train.buffers)

    return Inputs(train, view("val", "eval"), view("test", "eval"),
                  view("val", "aug1"), view("val", "aug2"))


def preview_config(ds, source):
    """Pin the real preflight to 08's published inputs, without manufacturing a lock."""
    sources = load(ROOT / "config/sources.json")
    digest = sources[ds]["split_sha256"] or sources[ds].get("preview_sha256")
    require(digest, f"{ds}: no reviewed split (#13)")
    if source != "random":
        require(sources[source]["sha256"] and sources[source]["review"],
                f"{source}: no approved checkpoint (#13)")
    return dict(datasets={ds: dict(split_sha256=digest, n_val=DATA[ds][0] * DATA[ds][1])},
                weights={w: sources[w]["sha256"] for w in ("mae", "simclr")})


def keys(dataset):
    return (np.array([row[0] for row in dataset.rows], dtype=str),
            np.array([row[1] for row in dataset.rows], dtype=np.int64))


def check_order(dataset, ids, labels):
    expected, targets = keys(dataset)
    require(np.array_equal(expected, ids) and np.array_equal(targets, labels),
            "ID or label mismatch across inputs")


def plot_ids(dataset, per_class):
    """Sample deterministically within every class. No dependence on model scores."""
    groups = [[] for _ in dataset.classes]
    for sid, label, _ in dataset.rows:
        groups[label].append(sid)
    require(min(map(len, groups)) >= per_class > 0, "plot quota outside validation split")

    def order(sid):
        return assets.digest(f"plot/42/{sid}".encode()), sid

    return sorted(sid for g in groups for sid in sorted(g, key=order)[:per_class])


def loader(dataset, batch_size, device, epoch=None, workers=0):
    # Isolate sampling from rank-dependent adapter initialization and earlier epochs.
    generator = torch.Generator().manual_seed(42 + (epoch or 0))
    return DataLoader(dataset, batch_size=batch_size, shuffle=epoch is not None,
                      drop_last=False, generator=generator, num_workers=workers,
                      pin_memory=device.type == "cuda")
