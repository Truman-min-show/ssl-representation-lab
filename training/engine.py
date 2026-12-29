"""Full-image extraction, epoch training and restartable last-epoch evaluation."""
import os
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

import analysis
import assets
from .inputs import check_order, loader
from .protocol import dump, load, require


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


@torch.no_grad()
def extract(model, dataset, device, cfg, workers=0):
    model.eval()
    ids, labels, features = [], [], []
    for batch in loader(dataset, cfg["eval_batch"], device, workers=workers):
        ids.extend(batch["sample_id"])
        labels.append(batch["label"])
        x = batch["image"].to(device, non_blocking=True)
        features.append(model.encode(x).cpu())
    x = torch.cat(features).numpy()
    y = torch.cat(labels).numpy()
    check_order(dataset, ids, y)
    require(x.shape == (len(ids), model.dim) and np.isfinite(x).all(), "invalid CLS features")
    return dict(ids=np.asarray(ids, dtype=str), labels=y, features=x)


@torch.no_grad()
def predict(model, features, device, cfg):
    model.eval()
    x = torch.from_numpy(features["features"])
    p = torch.cat([model.head(t.to(device)).softmax(1).cpu()
                   for t in x.split(cfg["eval_batch"])]).numpy()
    require(p.shape == (len(x), model.classes) and np.isfinite(p).all(), "invalid predictions")
    return dict(ids=features["ids"], probabilities=p, class_ids=np.arange(model.classes))


def calibration(a, b):
    require(np.array_equal(a["ids"], b["ids"]) and
            np.array_equal(a["labels"], b["labels"]), "repeated inference order differs")
    x, y = analysis.matrix(a["features"]), analysis.matrix(b["features"])
    require(x.shape == y.shape, "repeated feature shapes differ")
    cosine = np.sum(analysis.unit(x) * analysis.unit(y), axis=1).mean()
    d0 = abs(1 - float(np.clip(cosine, -1, 1)))
    n0 = abs(float(np.linalg.norm(y, axis=1).mean() / np.linalg.norm(x, axis=1).mean()) - 1)
    return dict(d0=d0, n0=n0, epsilon_D=max(1e-6, 2*d0), epsilon_N=max(1e-6, 2*n0))


def cached_features(path, binding, model, dataset, device, cfg, workers):
    stamp = path.with_suffix(".json")
    if stamp.exists():
        require(load(stamp) == {"binding": binding, "sha256": assets.file_hash(path)},
                "LP cache changed or belongs to a different run")
        arrays = analysis.read_npz(path)
        check_order(dataset, arrays["ids"], arrays["labels"])
        return arrays
    arrays = extract(model, dataset, device, cfg, workers)
    save_npz(path, **arrays)
    dump(stamp, {"binding": binding, "sha256": assets.file_hash(path)})
    return arrays


def train_epoch(model, data, optimizer, epoch, cfg, device, workers=0):
    model.train()
    torch.manual_seed(cfg["seed"] + epoch)
    effective = cfg["batch_size"]
    lp = model.method == "lp"
    micro = effective if lp else cfg["micro_batch"]
    require(effective % micro == 0, "micro batch must divide effective batch")
    batches = loader(data, micro, device, epoch, workers=0 if lp else workers)
    seen = 0
    correct = torch.zeros((), dtype=torch.long, device=device)
    total_loss = torch.zeros((), device=device)
    for batch in batches:
        if seen % effective == 0:
            size = min(effective, len(data) - seen)
            optimizer.zero_grad(set_to_none=True)
        images, labels = batch if lp else (batch["image"], batch["label"])
        x, y = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model.head(x) if lp else model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        # The final incomplete accumulation window uses its actual sample count.
        (loss / size).backward()
        correct += (logits.detach().argmax(1) == y).sum()
        total_loss += loss.detach()
        seen += len(y)
        if seen % effective == 0 or seen == len(data):
            optimizer.step()
    require(seen == len(data) and torch.isfinite(total_loss).item(), "invalid training epoch")
    return dict(train_top1=correct.item() / seen, train_loss=total_loss.item() / seen)


def save_state(path, binding, model, optimizer, history):
    tmp = path.with_suffix(".tmp")
    state = {"binding": binding, "history": history, "optimizer": optimizer.state_dict(),
             "tensors": {name: p.detach() for name, p in model.trainable().items()}}
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore(path, binding, model, optimizer, epochs):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["binding"] == binding, "resume mismatch: lock, operator, device or model")
    history = state["history"]
    require(0 < len(history) <= epochs and [x["epoch"] for x in history] ==
            list(range(1, len(history)+1)), "invalid checkpoint history")
    params = model.trainable()
    require(params.keys() == state["tensors"].keys(), "checkpoint parameter names changed")
    with torch.no_grad():
        for name, p in params.items():
            value = state["tensors"][name]
            require(value.shape == p.shape and value.dtype == p.dtype, "invalid tensor " + name)
            p.copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    return history


def peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def fit(model, data, run, binding, cfg, device, workers):
    recipe = cfg["lora" if model.lora else model.method]
    epochs = recipe["epochs"]
    optimizer = torch.optim.AdamW(model.trainable().values(), lr=recipe["lr"],
                                  weight_decay=cfg["weight_decay"], foreach=False)
    last = run / "last.pt"
    history = restore(last, binding, model, optimizer, epochs) if last.exists() else []
    train, val = data.train, None
    if model.method == "lp" and len(history) < epochs:
        cached = cached_features(run / "train_cache.npz", binding, model, train, device, cfg, workers)
        train = TensorDataset(torch.from_numpy(cached["features"]), torch.from_numpy(cached["labels"]))
        val = extract(model, data.val, device, cfg, workers)
    # Keep setup peaks (notably the LP feature cache) separate from per-epoch peaks.
    preparation_peak = peak(device)
    for epoch in range(len(history)+1, epochs+1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        record = train_epoch(model, train, optimizer, epoch, cfg, device, workers)
        current = val if val is not None else extract(model, data.val, device, cfg, workers)
        pred = predict(model, current, device, cfg)
        acc = float((current["labels"] == pred["probabilities"].argmax(1)).mean())
        record.update(epoch=epoch, val_top1=acc, seconds=time.perf_counter() - start,
                      peak_cuda_bytes=peak(device), preparation_peak_bytes=preparation_peak)
        history.append(record)
        save_state(last, binding, model, optimizer, history)
        print(f"{run.name} {epoch}/{epochs} train={record['train_top1']:.4f} val={acc:.4f}",
              flush=True)
    analysis.write_csv(run / "curve.csv", ["epoch", "train_top1", "val_top1"],
                       [(r["epoch"], r["train_top1"], r["val_top1"]) for r in history])
    dump(run / "history.json", history)
    return history


def final_test(model, data, run, cfg, device, workers):
    """Last epoch only. An interrupted export never triggers a second test evaluation."""
    path = run / "test.npz"
    checkpoint = assets.file_hash(run / "last.pt")
    if path.exists():
        test = analysis.read_npz(path)
        require(test["checkpoint"].item() == checkpoint, "test predictions from another epoch")
        check_order(data.test, test["ids"], test["labels"])
    else:
        x = extract(model, data.test, device, cfg, workers)
        test = predict(model, x, device, cfg)
        test.update(labels=x["labels"], checkpoint=np.array(checkpoint))
        save_npz(path, **test)
    metrics = analysis.classification(test["labels"], test["probabilities"], test["class_ids"])
    dump(run / "test.json", dict(metrics=metrics, checkpoint=checkpoint, n_test=len(data.test)))
    return metrics
