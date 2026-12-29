"""CIFAR-100 follow-up: refit matched linear heads on three training feature variants.

Use only trusted sealed archives held by the operator. No encoder, test predictions,
new test evaluation, hyperparameter selection or outputs inside the LP directories.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from probe_axes import digest, inputs, read, require


def refit(train, labels, val, y, cfg):
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset
    from training.engine import train_epoch

    # Same head type, seed, minibatch order and optimizer as the original LP.
    model = nn.Module()
    model.method = "lp"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        model.head = nn.Linear(cfg["feature_dim"], 100)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=cfg["lp"]["lr"],
                                  weight_decay=cfg["weight_decay"], foreach=False)
    data = TensorDataset(torch.from_numpy(train).float(), torch.from_numpy(labels).long())
    device = torch.device("cpu")
    for epoch in range(1, cfg["lp"]["epochs"]+1):
        train_epoch(model, data, optimizer, epoch, cfg, device)
    model.eval()
    with torch.no_grad():
        def predict(x):
            raw = torch.from_numpy(x).float()
            logits = torch.cat([model.head(batch) for batch in raw.split(cfg["eval_batch"])])
            require(torch.isfinite(logits).all().item(), "nonfinite logits")
            return logits.argmax(1).numpy()
        return predict(train) == labels, predict(val) == y


def compare(index, folder):
    import numpy as np
    train, val, y, weight, bias, ref = inputs(index, folder)
    with np.load(folder/"train_cache.npz", allow_pickle=False) as cache:
        labels = cache["labels"]
    cfg = read(Path("config/experiment.json"))
    require(cfg["seed"] == 42 and cfg["batch_size"] == 128 and cfg["eval_batch"] == 16
            and cfg["lp"] == {"lr": .001, "epochs": 30} and cfg["weight_decay"] == .01
            and cfg["feature_dim"] == 768, "configuration differs")
    mean = train.mean(0, keepdims=True)
    centered = train-mean
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered)
    require(eigenvalues[-10]-eigenvalues[-11] > 1e-11*eigenvalues[-1], "ambiguous cutoff")
    basis = vectors[:, -10:]

    def variants(x):
        v = (x-mean) @ basis @ basis.T
        require(np.allclose(v @ basis, (x-mean) @ basis, rtol=1e-10, atol=1e-10), "projection")
        return {"full": x, "keep10": mean+v, "drop10": x-v}

    tx, vx = variants(train), variants(val)
    require(all(np.max(np.abs(z.mean(0, keepdims=True)-mean)) < 1e-10 for z in tx.values()),
            "centroid changed")
    fixed = {}
    fitted = {}
    counts = {}
    for mode in ("full", "keep10", "drop10"):
        predicted = (vx[mode] @ weight.T+bias).argmax(1)
        if mode == "full":
            require(np.array_equal(predicted, ref), "original validation classifications")
        fixed[mode] = predicted == y
        train_ok, ok = refit(tx[mode], labels, vx[mode], y, cfg)
        fitted[mode] = ok
        counts[mode] = dict(fixed_correct=int(fixed[mode].sum()), refit_correct=int(ok.sum()),
                            refit_train_correct=int(train_ok.sum()),
                            gained_vs_fixed=int((~fixed[mode] & ok).sum()),
                            lost_vs_fixed=int((fixed[mode] & ~ok).sum()),
                            gained_vs_full=int((~fitted["full"] & ok).sum()),
                            lost_vs_full=int((fitted["full"] & ~ok).sum()))
    return dict(id=folder.name, n_train=len(train), n_val=len(val), counts=counts,
                energy10=float(eigenvalues[-10:].sum()/eigenvalues.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="approved CIFAR-100 split")
    parser.add_argument("--simclr", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    args = parser.parse_args()
    require(args.simclr.name == "cf_simclr_lp" and args.mae.name == "cf_mae_lp", "LP archives")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path.cwd().resolve()))
    import torch
    import numpy as np
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output = dict(operator="01", dataset="cf", split_sha256=digest(args.index),
                  purpose="post_hoc_validation_only", seed=42, selection="last", epochs=30,
                  lr=.001, weight_decay=.01, optimizer="AdamW", batch_size=128, k=10,
                  precision="fp32", fit_basis_on="train", preserve_train_mean=True,
                  torch=str(torch.__version__), numpy=np.__version__,
                  runs=[compare(args.index, d) for d in (args.simclr, args.mae)])
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
