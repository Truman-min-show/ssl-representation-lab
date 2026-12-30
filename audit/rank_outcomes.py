"""Tabulate test correctness transitions for the two PRESPECIFIED final checkpoints.

Optional local check for a trial owner. Does not load model weights or change any file.
Public results contain counts only. The caller supplies an already verified trial directory.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def tally(packet, truth, correct8, correct16):
    import numpy as np

    n, classes = (6000, 100) if packet.startswith("cf_") else (10000, 1000)
    x, y = correct8, correct16
    if (x.shape != (n,) or y.shape != (n,) or truth.shape != (n,) or
            x.dtype != bool or y.dtype != bool or
            not np.array_equal(np.bincount(truth), np.full(classes, n//classes))):
        raise ValueError("unexpected prediction or class counts")
    gain = np.bincount(truth[y], minlength=classes) - np.bincount(truth[x], minlength=classes)
    return dict(packet=packet, n_test=n, both_correct=int((x & y).sum()),
                r8_only=int((x & ~y).sum()), r16_only=int((~x & y).sum()),
                both_wrong=int((~x & ~y).sum()), classes_r8=int((gain < 0).sum()),
                classes_tied=int((gain == 0).sum()), classes_r16=int((gain > 0).sum()))


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_result(base, packet, method, ids, truth):
    import numpy as np

    rid = packet+"_"+method
    folder = base / rid
    checkpoint = folder/"last.pt"
    archive = folder/"test.npz"
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    seal = json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    for f in (archive, checkpoint, folder/"run.json"):
        if digest(f) != seal["files"][f.name]:
            raise ValueError(f"changed file for {rid}")
    if (meta["id"] != rid or meta["mode"] != "trial" or meta["synthetic"] is not False
            or meta["selection"] != "last" or meta["epochs"] != 20):
        raise ValueError("unexpected test checkpoint")
    with np.load(archive, allow_pickle=False) as z:
        p, classes = z["probabilities"], z["class_ids"]
        if (not np.array_equal(ids, z["ids"]) or not np.array_equal(truth, z["labels"]) or
                z["checkpoint"].item() != seal["files"][checkpoint.name] or
                not np.array_equal(np.sort(classes), np.unique(truth)) or
                p.shape != (len(ids), len(classes)) or not np.isfinite(p).all() or
                p.min() < 0 or p.max() > 1 or not np.allclose(p.sum(1), 1, atol=1e-5)):
            raise ValueError("inconsistent ordering, checkpoint or probabilities")
        correct = classes[p.argmax(1)] == truth
    if correct.mean() != meta["final_test"]["top1"]:
        raise ValueError("test score mismatch")
    return correct


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", choices=["cf_simclr", "cf_mae", "im_mae"])
    parser.add_argument("index", type=Path, help="approved cf.json or im.json")
    parser.add_argument("trial", type=Path, help="directory containing this packet's run folders")
    args = parser.parse_args()
    packet = args.packet
    sources = json.loads(Path("config/sources.json").read_text(encoding="utf-8"))
    if digest(args.index) != sources[packet[:2]]["split_sha256"]:
        raise ValueError("index differs from the reported split")
    test = json.loads(args.index.read_text(encoding="utf-8"))["splits"]["test"]
    ids, truth, _ = zip(*test)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate test ID")
    truth = np.asarray(truth)
    outcomes = [load_result(args.trial, packet, method, ids, truth) for method in ("r8", "r16")]
    result = tally(packet, truth, *outcomes)
    writer = csv.DictWriter(sys.stdout, fieldnames=result, lineterminator="\n")
    writer.writeheader()
    writer.writerow(result)


if __name__ == "__main__":
    main()
