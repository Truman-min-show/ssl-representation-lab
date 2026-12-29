"""Private synthetic integration check. Neither weights nor images are downloaded."""
import csv
import tempfile
from pathlib import Path

import torch

from .export import node_check, stage_packet
from .inputs import Inputs
from .protocol import DATA, WEIGHTS, fingerprint, plan, require, settings
from .runner import Job, run_packet


class Sample:
    classes = tuple(range(4))

    def __init__(self, ds, split, count, seed, view=0):
        self.rows = [(f"{ds}/{split}/{i:03}", i % 4, "") for i in range(count)]
        generator = torch.Generator().manual_seed(seed + 100 * (ds == "im"))
        self.images = torch.randn(count, 3, 32, 32, generator=generator)
        if view:
            self.images = self.images.flip(-view)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sid, label, _ = self.rows[i]
        return dict(sample_id=sid, label=label, image=self.images[i])


def sample_inputs(ds):
    return Inputs(Sample(ds, "train", 19, 1), Sample(ds, "val", 40, 2),
                  Sample(ds, "test", 12, 3), Sample(ds, "val", 40, 2, 1),
                  Sample(ds, "val", 40, 2, 2))


def tiny_backbone(source):
    from timm.models.vision_transformer import VisionTransformer
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed({"mae": 1, "simclr": 2, "random": 42}[source])
        return VisionTransformer(img_size=32, patch_size=16, embed_dim=768, depth=1,
                                 num_heads=12, mlp_ratio=0.5, num_classes=0).eval()


def example(packet, root, device):
    cfg = settings()
    cfg.update(blocks=1, batch_size=16, micro_batch=4, eval_batch=8, plot_per_class=dict(cf=10, im=10))
    for recipe in ("lp", "lora", "random"):
        cfg[recipe]["epochs"] = 1
    # Schema fixture for the unmodified Node validator. Only in the temporary sandbox.
    lock = dict(protocol="pr1-v1", seed=42, formula_sha256=fingerprint(["fixture", cfg]),
                release_sha256=fingerprint("synthetic check"),
                datasets={d: dict(n_val=40, split_sha256=fingerprint(["demo", d])) for d in DATA},
                weights={w: fingerprint(["demo", w]) for w in WEIGHTS})
    return Job(packet, "03", lock, "synthetic", cfg, root, device, synthetic=True)


def smoke(packet, device):
    print("SYNTHETIC ONLY: 32x32 inputs, one transformer block, 768-D CLS, no real results.")
    with tempfile.TemporaryDirectory(prefix="smoke03-") as tmp:
        root = Path(tmp)
        stage = root / "stage"
        for name in [packet] if packet else plan():
            job = example(name, root / "private", device)
            run_packet(job)
            doc = stage_packet(job, stage)
            require([r["id"] for r in doc["runs"]] == job.runs, "wrong run order")
        if not packet:
            node_check(stage)
            for filename, count in (("table", 18), ("rank", 4)):
                with (stage / "summary" / f"{filename}.csv").open(encoding="utf-8-sig") as f:
                    require(len(list(csv.DictReader(f))) == count, "incomplete synthetic summary")
    print("Synthetic check passed. Temporary results discarded.")
