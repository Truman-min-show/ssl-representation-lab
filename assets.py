"""08: offline, content-bound datasets and ViT-B/16 encoders."""
import argparse
import hashlib
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

from sources.check_candidates import CHECKSUMS, slip_state
from sources.cifar_split import clean_cifar
from sources.import_im04 import PackedImages, scan_im04

MAE = "78f46071f3e02ef39b9686a54c69b2f36c9d7f2c57f3ea5ca9ffc2d62ce4c3ba"
SIMCLR = CHECKSUMS["slip-simclr"]
SPLITS = ("train", "val", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def partition(records):
    groups, seen = defaultdict(list), set()
    for sid, label, sha in records:
        if sid in seen:
            raise ValueError(f"duplicate ID: {sid}")
        seen.add(sid)
        groups[label].append((sid, label, sha))
    result = {key: [] for key in SPLITS}
    for label, rows in sorted(groups.items()):
        if len(rows) < 10:
            raise ValueError("too few samples")
        rows.sort(key=lambda row: (digest(f"42/{row[0]}".encode()), row[0]))
        k = len(rows) // 10
        for key, part in zip(SPLITS, (rows[2*k:], rows[:k], rows[k:2*k])):
            result[key].extend(part)
    return {key: sorted(rows) for key, rows in result.items()}


def cifar(path):
    if file_hash(path) != "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec":
        raise ValueError("wrong CIFAR-100 binary archive")
    records, buffers = [], {}
    with tarfile.open(path, "r:gz") as archive:
        def read(name):
            return archive.extractfile("cifar-100-binary/" + name).read()
        classes = read("fine_label_names.txt").decode().splitlines()
        for part, count in (("train", 50000), ("test", 10000)):
            buf = buffers[part] = read(part + ".bin")
            if len(buf) != count * 3074:
                raise ValueError("bad CIFAR record count")
            for i in range(count):
                row = buf[i*3074:(i+1)*3074]
                records.append((f"{part}/{i:05d}", row[1], digest(row)))
    return classes, records, buffers


def scan(dataset, root):
    if dataset == "cf":
        names, records, buffers = cifar(root)
        count, size = 100, 600
    elif dataset == "im":
        if (root / "images.tar").is_file():
            return scan_im04(root)
        names = sorted(p.name for p in root.iterdir() if p.is_dir())
        count, size = 1000, 100
        if len(names) != count:
            raise ValueError("expected 1000 classes")
        records, buffers = [], {}
        for label, name in enumerate(names):
            for path in (root / name).rglob("*"):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    path.resolve().relative_to(root.resolve())
                    records.append((path.relative_to(root).as_posix(), label, file_hash(path)))
    else:
        raise ValueError(dataset)
    from collections import Counter
    if len(set(names)) != count or len(names) != count or Counter(
            r[1] for r in records) != {i: size for i in range(count)}:
        raise ValueError("check classes and per-class counts")
    index = dict(dataset=dataset, seed=42, classes=names, splits=partition(records))
    if dataset == "cf":
        index["splits"] = clean_cifar(index["splits"], buffers)
    return index, buffers


def encode(index):
    return json.dumps(index, sort_keys=True, separators=(",", ":")).encode("ascii")


def transform(image, sid, view):
    from torchvision.transforms import functional as F, InterpolationMode
    image = F.resize(image.convert("RGB"), [224, 224], InterpolationMode.BICUBIC)
    if view in ("aug1", "aug2"):
        rng = random.Random(f"42/{sid}/{view}")
        side = rng.randint(168, 224)
        x, y = (rng.randint(0, 224-side) for _ in range(2))
        image = F.resized_crop(image, y, x, side, side, [224, 224], InterpolationMode.BICUBIC)
        if rng.random() < .5:
            image = F.hflip(image)
    return F.normalize(F.to_tensor(image), [.485, .456, .406], [.229, .224, .225])


class Samples:
    def __init__(self, root, index, split, view, buffers):
        self.root, self.buffers, self.view = root, buffers, view
        self.classes = index["classes"]
        self.rows = index["splits"][split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        import io
        sid, label, sha = self.rows[i]
        if isinstance(self.buffers, PackedImages):
            image = Image.open(io.BytesIO(self.buffers.read(sid, sha)))
        elif self.buffers:
            import numpy as np
            part, num = sid.split("/")
            start = int(num) * 3074 + 2
            pixels = np.frombuffer(self.buffers[part], "uint8", 3072, start)
            image = Image.fromarray(pixels.reshape(3, 32, 32).transpose(1, 2, 0))
        else:
            data = (self.root / sid).read_bytes()
            if digest(data) != sha:
                raise ValueError("image changed")
            image = Image.open(io.BytesIO(data))
        with image:
            return dict(sample_id=sid, label=label, image=transform(image, sid, self.view))


def build_dataset(dataset, split, view, config):
    if split not in SPLITS or view not in ("eval", "train", "aug1", "aug2"):
        raise ValueError("invalid split/view")
    root = Path(config["roots"][dataset])
    index, buffers = scan(dataset, root)
    expected = config["datasets"][dataset]
    if (digest(encode(index)) != expected["split_sha256"] or
            len(index["splits"]["val"]) != expected["n_val"]):
        raise ValueError("dataset differs from lock")
    return Samples(root, index, split, view, buffers)


def load_backbone(source, config):
    if source not in ("random", "mae", "simclr"):
        raise ValueError(source)
    if source != "random":
        expected = config["weights"][source]
        approved = MAE if source == "mae" else SIMCLR
        if approved != expected:
            raise ValueError("unapproved checkpoint")
        path = config["paths"][source]
        if file_hash(path) != expected:
            raise ValueError("checkpoint differs from lock")
    import timm
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = timm.create_model("vit_base_patch16_224", pretrained=False,
                                  num_classes=0, global_pool="token")
    if source == "simclr":
        # Meta's pure SimCLR checkpoint contains the encoder, projector and optimizer.
        # The restricted reader checks SIMCLR_VITB16 at epoch 25 and keeps only module.visual.
        model.load_state_dict(slip_state(path), strict=True)
    elif source == "mae":
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(path)), strict=True)
    model.eval()
    with torch.no_grad():
        x = torch.linspace(-1, 1, 3*224*224).reshape(1, 3, 224, 224)
        tokens = model.forward_features(x)
        cls = model(x)
        if (tokens.shape != (1, 197, 768) or cls.shape != (1, 768)
                or not torch.isfinite(cls).all() or not torch.equal(tokens[:, 0], cls)):
            raise ValueError("full-image CLS check failed")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["cf", "im"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    index, _ = scan(args.dataset, args.root)
    payload = encode(index)
    out = Path("private") / (args.dataset + ".json")
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(payload)
    print(digest(payload), {k: len(v) for k, v in index["splits"].items()})
