"""Cross-check whole-image CIFAR metrics using binary RGB planes and a full Gram matrix."""
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
import torch

import assets
from training.inputs import local_config, preview_config
from training.model import configure_device
from training.protocol import require


class Validation:
    def __init__(self, private, ref):
        meta = (private / "cf.json").read_bytes()
        require(hashlib.sha256(meta).hexdigest() == ref["datasets"]["cf"]["split_sha256"],
                "index differs from registered validation split")
        self.rows = json.loads(meta)["splits"]["val"]
        archive = private / "cf.tar.gz"
        require(assets.file_hash(archive) ==
                "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec",
                "unrecognized archive")
        with tarfile.open(archive, "r:gz") as stream:
            self.buffers = {k: stream.extractfile(f"cifar-100-binary/{k}.bin").read()
                            for k in ("train", "test")}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sid, label, checksum = self.rows[i]
        part, n = sid.split("/")
        pos = int(n) * 3074
        row = self.buffers[part][pos:pos + 3074]
        require(hashlib.sha256(row).hexdigest() == checksum and row[1] == label,
                "record or fine label changed")
        planes = [Image.frombytes("L", (32, 32), row[j:j+1024]) for j in (2, 1026, 2050)]
        image = Image.merge("RGB", planes).resize((224, 224), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        mean = torch.tensor([.485, .456, .406])[:, None, None]
        std = torch.tensor([.229, .224, .225])[:, None, None]
        return (x - mean) / std


def geometry(x, y):
    x = x.astype(np.float64)
    z = x / np.linalg.norm(x, axis=1, keepdims=True)
    sums = np.stack([z[y == c].sum(axis=0) for c in range(100)])
    same = np.square(sums).sum() - len(z)
    other = np.square(z.sum(axis=0)).sum() - len(z) - same
    intra = 1 - same / (6000 * 59)
    inter = 1 - other / (6000 * 5940)
    gram = z @ z.T
    np.exp(4 * (gram - 1), out=gram)
    np.fill_diagonal(gram, 0)
    u = np.log(gram.sum() / (6000 * 5999))
    centered = x - x.mean(axis=0)
    ev = np.linalg.eigvalsh(centered.T @ centered)[::-1]
    e = np.cumsum(ev) / ev.sum()
    return dict(uniformity=u, intra_cos=intra, inter_cos=inter, ratio_cos=intra/inter,
                feat_e10=e[9], feat_e50=e[49]), e[0]


@torch.inference_mode()
def check(private):
    device = configure_device("cuda")
    report = json.loads((private / "audit-01-cf.json").read_text(encoding="utf-8"))
    ref = preview_config("cf", "mae")
    data = Validation(private, ref)
    labels = np.array([row[1] for row in data.rows])
    require(np.array_equal(np.bincount(labels), np.full(100, 60)), "invalid labels")
    loader = torch.utils.data.DataLoader(data, batch_size=16, num_workers=4)
    for source in ("simclr", "mae"):
        net = assets.load_backbone(source, local_config(private, ref)).eval().to(device)
        features = torch.cat([net.forward_features(batch.to(device))[:, 0].cpu()
                              for batch in loader]).numpy()
        stats, first = geometry(features, labels)
        diff = max(abs(float(v) - report[source][k]) for k, v in stats.items())
        print(source, "first component", float(first), "max absolute error", diff, flush=True)
        require(np.isfinite(list(stats.values())).all() and diff < 1e-6, "failed cross-check")
        del net


if __name__ == "__main__":
    check(Path("private"))
