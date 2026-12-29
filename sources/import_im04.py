"""Read 04's pinned local archive in place. Never resample or extract members."""
import csv
import hashlib
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


# The original files from PR #17. These are not the digest of the group's im.json.
EXPECTED = {
    "index.csv": "4dde23f1ffbfe39f23295a0f6602b7737a0dd8bcc71fe7a3fda351896dee5841",
    "source.json": "46a434a9c33f9bdcabbb0a8ac72bdbed0cf2a3f8d849e728bfe1c108e196cb88",
    "images.tar": "8a1c01fd75161987046816f35a9decbd2416f77a1111b2564733c50d28d67fd1",
}
CLASSES = 1000
PER_CLASS = {"train": 80, "val": 10, "test": 10}


@dataclass
class PackedImages:
    path: Path
    offsets: dict

    def read(self, sid, sha):
        # No shared stream position or unpicklable file handles in DataLoader workers.
        offset, length = self.offsets[sid]
        with self.path.open("rb") as archive:
            archive.seek(offset)
            data = archive.read(length)
        if len(data) != length or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("im04 image changed")
        return data


def scan_im04(root):
    """Return the assets.scan contract, preserving 04's IDs, labels and split membership."""
    root = Path(root)
    for name, expected in EXPECTED.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"im04 {name} differs from the pinned version")

    splits = {key: [] for key in PER_CLASS}
    archive = PackedImages(root / "images.tar", {})
    coordinates, pixels, contents = set(), set(), set()
    with (root / "index.csv").open(encoding="utf-8", newline="") as stream, \
            tarfile.open(archive.path, "r:") as members:
        for row, member in zip(csv.DictReader(stream), members, strict=True):
            split, label = row["split"], int(row["label"])
            shard, position = int(row["shard"]), int(row["row"])
            sid, sha, rgb = row["sample_id"], row["sha256"], row["rgb_sha256"]
            stem, _, extension = sid.rpartition(".")
            if (split not in splits or not 0 <= label < CLASSES or not 0 <= shard < 6
                    or position < 0 or extension not in ("jpg", "png", "webp")
                    or stem != f"{split}/{label:04d}/s{shard:02d}_{position:06d}"):
                raise ValueError("im04 split, label or source coordinates disagree with ID")
            location = (int(row["offset"]), int(row["length"]))
            if (not member.isfile() or member.name != sid or member.size <= 0
                    or location != (member.offset_data, member.size)):
                raise ValueError("im04 archive and CSV disagree")
            if (shard, position) in coordinates or sha in contents or rgb in pixels:
                raise ValueError("im04 repeated source row, image bytes or RGB digest")
            coordinates.add((shard, position))
            contents.add(sha)
            pixels.add(rgb)
            archive.offsets[sid] = location
            splits[split].append((sid, label, sha))

    for split, rows in splits.items():
        if Counter(r[1] for r in rows) != dict.fromkeys(range(CLASSES), PER_CLASS[split]):
            raise ValueError(f"im04 incorrect class counts in {split}")
        rows.sort()
    # Numeric label IDs are not WNIDs. Do not infer a semantic mapping from directory order.
    classes = [f"{i:04d}" for i in range(CLASSES)]
    return dict(dataset="im", seed=42, classes=classes, splits=splits), archive
