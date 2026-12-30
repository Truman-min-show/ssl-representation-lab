"""Recompute 01's independent CIFAR validation audit. No training or packet export."""
import argparse
import json
from pathlib import Path

import numpy as np

import analysis
import assets
from training.engine import calibration, extract
from training.inputs import check_order, load_inputs, local_config, preview_config
from training.model import Model, configure_device
from training.protocol import require, settings


def verify(private, workers):
    device, cfg = configure_device("cuda"), settings()
    sources = ("simclr", "mae")
    inputs = {s: preview_config("cf", s) for s in sources}
    require(inputs["mae"] == inputs["simclr"], "inconsistent input references")
    ref = inputs["simclr"]
    data = load_inputs("cf", private, ref)
    result = dict(split_sha256=ref["datasets"]["cf"]["split_sha256"],
                  n_val=len(data.val), weights=ref["weights"], eval_batch=cfg["eval_batch"])
    for source in sources:
        backbone = assets.load_backbone(source, local_config(private, ref))
        model = Model(backbone, 100, "raw", cfg).to(device)

        def forward(view):
            print(source, view, flush=True)
            out = extract(model, getattr(data, view), device, cfg, workers)
            check_order(data.val, out["ids"], out["labels"])
            require(out["features"].dtype == np.float32, "unexpected dtype")
            return out

        a, b = forward("val"), forward("val")
        x, y = a["features"], a["labels"]
        require(x.shape == (6000, 768) and np.array_equal(np.bincount(y), np.full(100, 60)),
                "unexpected feature dimensions or labels")
        cal = calibration(a, b)
        require(np.array_equal(x, b["features"]), "repeated frozen inference changed")
        aug1, aug2 = forward("aug1"), forward("aug2")
        stats, counts = analysis.pair_stats(x, y, block=512)
        require(counts.tolist() == [177000, 17820000], "unexpected validation pair counts")
        require(stats["inter_cos"] > 0, "undefined cosine distance ratio")
        spec = analysis.spectrum(x, center=True)
        stats.update(calibration=cal, pairs_intra_inter=counts.tolist(),
                     ratio_cos=stats["intra_cos"] / stats["inter_cos"],
                     alignment=analysis.alignment(aug1["features"], aug2["features"]),
                     feat_e10=analysis.e_at(spec, 10), feat_e50=analysis.e_at(spec, 50))
        result[source] = stats
        print(source, stats, flush=True)
        del model, backbone
    result["mae_minus_simclr"] = {
        key: result["mae"][key] - result["simclr"][key] for key in ("uniformity", "ratio_cos")
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=Path("private"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.private / "audit-01-cf.json"
    record = verify(args.private, args.workers)
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(record["mae_minus_simclr"])
