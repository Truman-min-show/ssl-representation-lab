"""Non-training checks with local reviewed inputs, plus a synthetic device test."""
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import analysis
import assets
from .engine import save_npz
from .inputs import load_inputs, local_config, preview_config
from .model import Model
from .protocol import expected_lock, plan, require, resources, settings


def check_batch(backbone, images, classes, methods, cfg, device, exercise=False):
    """Check 08's full-size CLS and injected models. Backprop only with synthetic images."""
    backbone.eval()
    baseline = None
    for method in methods:
        model = Model(copy.deepcopy(backbone), classes, method, cfg).to(device)
        with torch.no_grad():
            first = model.encode(images)
            again = model.encode(images)
            require(torch.isfinite(first).all() and torch.equal(first, again)
                    and torch.all(first.norm(dim=1) > 0), "invalid or irreproducible CLS")
            if baseline is None:
                baseline = first
            require(torch.equal(first, baseline), "initial adapter changed the original features")
        if exercise and method != "raw":
            model.train()
            prior = model.frozen_digest()
            opt = torch.optim.AdamW(model.trainable().values(), lr=0.0005, foreach=False)
            inputs = model(images)
            F.cross_entropy(inputs, torch.arange(len(images), device=device)).backward()
            require(all(p.grad is not None and torch.isfinite(p.grad).all()
                        for p in model.trainable().values()), "missing or invalid gradient")
            opt.step()
            require(prior == model.frozen_digest(), "unexpected update to frozen parameters")
            with torch.no_grad():
                unchanged = torch.equal(model.eval().encode(images), first)
                require(unchanged == (method == "lp"), "unexpected effect on features")
            del opt, inputs
        print(method, tuple(first.shape), model.counts, model.lora or "", flush=True)
        del model
    return baseline.cpu().numpy()


def check_feature_io(private, rows, features):
    """Exercise the real writer and 09's sorted reader on one validation batch."""
    ids = np.array([row[0] for row in rows], dtype=str)
    labels = np.array([row[1] for row in rows], dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix="preflight-", dir=private) as tmp:
        save_npz(Path(tmp) / "features.npz", ids=ids, labels=labels, features=features)
        saved_ids, saved_features, saved_labels = analysis.load_features(tmp)
        require(np.array_equal(saved_ids, ids) and np.array_equal(saved_labels, labels)
                and np.array_equal(saved_features, features), "validation feature export mismatch")


def device_check(device):
    cfg = settings()
    x = torch.randn(2, 3, 224, 224, device=device)
    check_batch(assets.load_backbone("random", {}), x, 100,
                ("raw", "lp", "r8", "r16", "random"), cfg, device, exercise=True)
    print("Synthetic ViT-B/16 device check passed. No dataset, no formal training.")


def check_inputs(packet, private, device, lock=None):
    cfg = settings()
    for ds, source in resources(packet):
        inputs = lock if lock is not None else preview_config(ds, source)
        data = load_inputs(ds, private, inputs, preview=lock is None)
        backbone = assets.load_backbone(source, local_config(private, inputs))
        batch = []
        # No held-out test images, no optimizer. Check deterministic views by ID.
        for view in (data.val, data.aug1, data.aug2):
            rows = [view[i] for i in range(cfg["eval_batch"])]
            keys = [(r["sample_id"], r["label"]) for r in rows]
            require(keys == [(r[0], r[1]) for r in data.val.rows[:len(rows)]],
                    "view ID or label mismatch")
            x = torch.stack([r["image"] for r in rows])
            require(x.shape[1:] == (3, 224, 224) and torch.isfinite(x).all(), "invalid RGB input")
            require(torch.equal(x[0], view[0]["image"]), "nonrepeatable view")
            batch.append(x)
        require(not torch.equal(batch[1], batch[2]), "identical augmentation batches")
        methods = ("random",) if source == "random" else ("raw", "lp", "r8", "r16")
        features = check_batch(backbone, batch[0].to(device), data.classes, methods, cfg, device)
        check_feature_io(private, data.val.rows[:len(features)], features)
        print("Validation feature round trip passed. Temporary batch discarded.")
        print(ds, source, "train/val/test", len(data.train), len(data.val), len(data.test),
              inputs["datasets"][ds]["split_sha256"], flush=True)
        del data, backbone


def candidate(private, device):
    from .protocol import dump
    folder = private / "candidate"
    lock = expected_lock()
    for name in plan():
        check_inputs(name, private, device, lock)
    require(lock == expected_lock(folder), "sources changed during review")
    dump(folder / "lock.json", lock)
    print("Private candidate only. Review and publish through the group PR process.")
