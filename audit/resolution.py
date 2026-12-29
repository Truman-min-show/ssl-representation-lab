"""Matched resolution check for the two frozen im04 encoders, validation only.

Run from the repository root with authorized local inputs. Print aggregate JSON
only. The independent archive, training code and original H1 comparisons are unchanged.
"""
import argparse
from pathlib import Path
import io
import json
import sys


class InputPairs:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image
        import assets
        sid, label, sha = self.samples.rows[i]
        with Image.open(io.BytesIO(self.samples.buffers.read(sid, sha))) as im:
            original = im.convert("RGB")
            if original.size != (224, 224):
                raise ValueError("expected the im04 resolution")
            small = original.resize((32, 32), resample=Image.Resampling.BICUBIC)
            # The same evaluation preprocessing performs the 32 to 224 resize.
            return (i, label, assets.transform(original, sid, "eval"),
                    assets.transform(small, sid, "eval"))


def geometry(x, labels):
    import analysis
    import numpy as np
    from training.protocol import require
    require(x.shape == (10000, 768) and np.isfinite(x).all(), "invalid feature matrix")
    stats, counts = analysis.pair_stats(x, labels, 512)
    require(tuple(counts) == (45000, 49950000), "different validation population")
    z = analysis.unit(x.astype(np.float64))
    # Independent checks from per-class sums and all ordered off-diagonal pairs.
    sums = np.zeros((1000, 768), dtype=np.float64)
    np.add.at(sums, labels, z)
    within = 1000*10**2 - np.sum(sums**2)
    total = len(z)**2 - np.sum(z.sum(0)**2)
    kernel = 0.
    for offset in range(0, len(z), 250):
        block = 4*(z[offset:offset+250] @ z.T - 1.)
        ids = np.arange(len(block))
        block[ids, offset+ids] = -np.inf
        kernel += np.exp(block).sum()
    independent = (within/90000, (total-within)/99900000, np.log(kernel/(len(z)*(len(z)-1))))
    keys = ("intra_cos", "inter_cos", "uniformity")
    require(max(abs(stats[k]-v) for k, v in zip(keys, independent)) < 1e-10,
            "inconsistent cosine statistics")
    stats["ratio_cos"] = stats["intra_cos"]/stats["inter_cos"]
    return stats, z


def evaluate(source, cfg, device, pairs, workers):
    import torch
    import numpy as np
    import assets
    from training.protocol import require
    print("Evaluating", source, len(pairs), file=sys.stderr, flush=True)
    net = assets.load_backbone(source, cfg).eval().requires_grad_(False).to(device)
    rows = pairs.samples.rows
    ref = np.array([row[1] for row in rows])
    native, reduced = [], []
    count = 0
    with torch.inference_mode():
        for idx, labels, normal, low in torch.utils.data.DataLoader(
                pairs, batch_size=16, num_workers=workers, shuffle=False):
            end = count+len(idx)
            require(torch.equal(idx, torch.arange(count, end)) and
                    np.array_equal(ref[count:end], labels.numpy()), "ordered validation images")
            native.append(net(normal.to(device)).cpu().numpy())
            reduced.append(net(low.to(device)).cpu().numpy())
            count = end
    require(count == 10000 and np.array_equal(np.bincount(ref), np.full(1000, 10)),
            "wrong validation population")
    first, z = geometry(np.concatenate(native), ref)
    second, w = geometry(np.concatenate(reduced), ref)
    cosine = np.sum(z*w, axis=1)
    require(np.isfinite(cosine).all() and np.allclose(1-cosine, ((z-w)**2).sum(1)/2,
            rtol=0, atol=1e-12), "paired direction check")
    return {"native": first, "via32": second, "mean_paired_cos": float(cosine.mean())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, default=Path("private"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--workers", type=int, default=0)
    args = cli.parse_args()
    sys.path.insert(0, str(Path.cwd().resolve()))
    import torch
    import PIL
    import assets
    from training.inputs import local_config
    from training.model import configure_device
    from training.protocol import local_lock, require

    lock = local_lock()
    config = local_config(args.private, lock)
    digest = lock["datasets"]["im"]["split_sha256"]
    require(assets.file_hash(args.private/"im.json") == digest, "im04 split changed")
    samples = assets.build_dataset("im", "val", "eval", config)
    require(isinstance(samples.buffers, assets.PackedImages) and len(samples) == 10000, "im04 only")
    pairs = InputPairs(samples)
    require(all(torch.equal(pairs[i][2], samples[i]["image"]) for i in (0, 5000, 9999)),
            "control preprocessing changed")
    device = configure_device(args.device)
    results = {key: evaluate(key, config, device, pairs, args.workers) for key in ("simclr", "mae")}
    diffs = {v: {k: results["mae"][v][k]-results["simclr"][v][k]
                 for k in ("uniformity", "ratio_cos")} for v in ("native", "via32")}
    print(json.dumps(dict(purpose="post_hoc_validation_only", operator="01",
                          release_sha256=lock["release_sha256"], split_sha256=digest,
                          weights=lock["weights"], resize="RGB/Pillow bicubic 224-32-224",
                          n_val=len(pairs), seed=42, precision="fp32", eval_batch=16,
                          pillow=PIL.__version__, torch=str(torch.__version__),
                          results=results, mae_minus_simclr=diffs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
