"""Build a private 1000 x 100 subset from an authorized, unpacked ILSVRC2012 train."""
import argparse
import hashlib
import os
import re
import tempfile
from pathlib import Path


# SHA-256 of the sorted ILSVRC-1k synsets joined by LF, without a final LF.
SYNSETS = "385e0240499426c022b773be1ae4da780f057b89c9694c7f47199f62746b6edd"
TRAIN_SIZE = 1_281_167


def ordered_candidates(folder):
    """Selection and the later train/val/test allocation use different hash inputs."""
    pattern = re.compile(re.escape(folder.name) + r"_[0-9]+\.JPEG")
    names = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if not entry.is_file(follow_symlinks=False) or not pattern.fullmatch(entry.name):
                raise ValueError("expected original ILSVRC2012 training filenames")
            names.append(entry.name)

    def rank(name):
        key = f"im-mini-v1/42/{folder.name}/{name}".encode("ascii")
        return hashlib.sha256(key).digest(), name

    return sorted(names, key=rank)


def select_class(folder, target, seen, count=100):
    names = ordered_candidates(folder)
    target.mkdir()
    selected = 0
    for name in names:
        data = (folder / name).read_bytes()
        if not data:
            raise ValueError("empty image file")
        fingerprint = hashlib.sha256(data).digest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        (target / name).write_bytes(data)
        selected += 1
        if selected == count:
            return len(names)
    raise ValueError("too few distinct training images in a class")


def prepare(train):
    train = train.resolve(strict=True)
    out = Path("private/im").resolve()
    if out.exists() or Path("private/im").is_symlink():
        raise FileExistsError("private/im already exists; no files were replaced")
    if out.parent != Path.cwd() / "private" or train in out.parents:
        raise ValueError("use a local private directory outside the source tree")
    folders = sorted(p for p in train.iterdir() if p.is_dir())
    ids = "\n".join(p.name for p in folders).encode("utf-8")
    if len(folders) != 1000 or hashlib.sha256(ids).hexdigest() != SYNSETS:
        raise ValueError("expected the 1000 ILSVRC2012 train synset directories")
    if any(p.is_symlink() or p.resolve().parent != train for p in folders):
        raise ValueError("unexpected linked class directory")
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="im-stage-") as tmp:
        staged = Path(tmp) / "im"
        staged.mkdir()
        seen = set()
        total = sum(select_class(p, staged / p.name, seen) for p in folders)
        if total != TRAIN_SIZE or len(seen) != 100_000:
            raise ValueError("unexpected ILSVRC2012 train or subset size")
        if out.exists():
            raise FileExistsError("private/im already exists")
        staged.rename(out)
    print("im-mini-v1: 1000 classes, 100000 files. Next: python assets.py im private/im")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="authorized train/<synset>/<synset>_*.JPEG tree")
    prepare(parser.parse_args().train)
