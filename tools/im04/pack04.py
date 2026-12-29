"""Rebuild the 04 pilot dataset from stable shard and row coordinates."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from fetch_train import REPO, REV, SHARDS, fetch, sha
from reproduce import ROOT

EXPECTED = {
    "images.tar": "8a1c01fd75161987046816f35a9decbd2416f77a1111b2564733c50d28d67fd1",
    "index.csv": "4dde23f1ffbfe39f23295a0f6602b7737a0dd8bcc71fe7a3fda351896dee5841",
    "source.json": "46a434a9c33f9bdcabbb0a8ac72bdbed0cf2a3f8d849e728bfe1c108e196cb88",
}
COUNTS = {"train": 80, "val": 10, "test": 10}


def verify(folder):
    for name, digest in EXPECTED.items():
        if sha(folder / name) != digest:
            raise ValueError(f"{name} differs from the 04 reference; do not mix splits")
        print("SHA256 OK", name, digest)
    with (folder / "index.csv").open(encoding="utf8", newline="") as f:
        counts = Counter((int(row["label"]), row["split"]) for row in csv.DictReader(f))
    if counts != {(i, k): v for i in range(1000) for k, v in COUNTS.items()}:
        raise ValueError("Unexpected label distribution")


def select(cache, offline):
    pools = [[] for _ in range(1000)]
    for shard, path in enumerate(fetch(cache, offline)):
        row = 0
        for batch in pq.ParquetFile(path).iter_batches(512, columns=["image", "label"]):
            for sample in batch.to_pylist():
                label = int(sample["label"])
                if not 0 <= label < 1000:
                    raise ValueError(label)
                if len(pools[label]) < 116:
                    pools[label].append((shard, row, sample["image"]["bytes"]))
                row += 1
    rng = np.random.default_rng(42)
    splits = [k for k, n in COUNTS.items() for _ in range(n)]
    selected, seen, bad = [], set(), Counter()
    for label, items in enumerate(pools):
        rng.shuffle(items)
        n = 0
        for shard, row, data in items:
            try:
                with Image.open(io.BytesIO(data)) as im:
                    if im.size != (224, 224):
                        raise ValueError("wrong size")
                    ext = {"JPEG": "jpg", "WEBP": "webp", "PNG": "png"}[im.format]
                    rgb = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            except (OSError, ValueError, KeyError):
                bad["decode_or_size"] += 1
                continue
            if rgb in seen:
                bad["identical_rgb"] += 1
                continue
            seen.add(rgb)
            split = splits[n]
            sid = f"{split}/{label:04d}/s{shard:02d}_{row:06d}.{ext}"
            selected.append((sid, label, split, shard, row, data, rgb))
            n += 1
            if n == 100:
                break
        if n != 100:
            raise ValueError(f"Not enough images in class {label}")
        items.clear()
        if (label + 1) % 100 == 0:
            print("Classes processed", label + 1, "/ 1000")
    return sorted(selected, key=lambda r: r[0]), bad


def build(folder, cache, offline):
    rows, bad = select(cache, offline)
    with tarfile.open(folder / "images.tar", "w", format=tarfile.USTAR_FORMAT) as archive, \
            (folder / "index.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("sample_id label split shard row offset length sha256 rgb_sha256".split())
        for sid, label, split, shard, row, data, rgb in rows:
            member = tarfile.TarInfo(sid)
            member.size = len(data)
            offset = archive.offset + 512
            archive.addfile(member, io.BytesIO(data))
            writer.writerow([sid, label, split, shard, row, offset, len(data),
                             hashlib.sha256(data).hexdigest(), rgb])
    info = dict(repo=REPO, revision=REV, partition="train",
                files=[[name, digest] for name, _, digest in SHARDS],
                classes=1000, per_class=list(COUNTS.values()),
                counts={k: n * 1000 for k, n in COUNTS.items()}, image_size=[224, 224],
                selection="In shard/row order, first up to quota+16 candidates per label; "
                          "numpy default_rng(42) per ascending class, skip undecodable or identical RGB. "
                          "Train, val, test in shuffled order.",
                seed=42, discarded=dict(bad), pilot=False,
                tar_sha256=sha(folder / "images.tar"), split_sha256=sha(folder / "index.csv"))
    # Match the Windows reference file even on Linux.
    (folder / "source.json").write_bytes(json.dumps(info, indent=2).replace("\n", "\r\n").encode())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--cache", type=Path, default=ROOT / "cache")
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    target = ROOT / "imagenet-mini"
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.verify_only or target.exists():
        verify(target)
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp) / "build"
            folder.mkdir()
            build(folder, args.cache, args.offline)
            verify(folder)
            folder.rename(target)
    print("PASS 1000 classes | train 80000 | val 10000 | test 10000")
    print(target)


if __name__ == "__main__":
    main()
