"""One validated packet, one private directory per run, one final evaluation per model."""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import analysis
import assets
from .engine import calibration, extract, final_test, fit, peak, predict, save_npz
from .inputs import keys, load_inputs, local_config, plot_ids
from .model import Model
from .protocol import PAIRED, dump, fingerprint, load, plan, require, resources


@dataclass(frozen=True)
class Job:
    packet: str
    operator: str
    lock: dict
    release_commit: str
    cfg: dict
    private: Path
    device: torch.device
    workers: int = 0
    synthetic: bool = False

    @property
    def runs(self):
        return plan()[self.packet]["runs"]

    @property
    def folder(self):
        return self.private / "runs" / fingerprint(self.lock)[:16] / self.packet

    @property
    def mode(self):
        return "trial" if self.lock.get("mode") == "trial" else "run"

    def binding(self, run_id):
        # Machine-dependent fields remain private. Recheck before reusing a completed run.
        device = (torch.cuda.get_device_name(self.device) if self.device.type == "cuda"
                  else f"cpu/{torch.get_num_threads()}")
        return fingerprint([self.lock, self.release_commit, self.cfg, run_id, self.operator,
                            self.synthetic, device, torch.__version__, torch.version.cuda])


def verify_completed(job, run_id):
    run = job.folder / run_id
    record = load(run / "complete.json")
    require(record["binding"] == job.binding(run_id), "different run context, cannot reuse")
    for name, sha in record["files"].items():
        require(Path(name).name == name and assets.file_hash(run / name) == sha,
                f"{run_id}: changed private artifact {name}")
    return load(run / "run.json")


def describe(job, run_id, model, data):
    ds = run_id.split("_")[0]
    method = model.method
    cfg = job.cfg
    recipe = None if method == "raw" else cfg["lora" if model.lora else method]
    action = job.mode
    command = (f"python train.py {action} --packet-id {job.packet} --operator {job.operator}"
               f" --device {job.device.type} --workers {job.workers}")
    return dict(id=run_id, synthetic=job.synthetic, operator=job.operator, mode=action,
                release_commit=job.release_commit, lock_sha256=fingerprint(job.lock),
                command="python train.py smoke" if job.synthetic else command,
                seed=cfg["seed"], feature_dim=cfg["feature_dim"], n_classes=data.classes,
                n_val=len(data.val), precision="fp32", eval_batch=cfg["eval_batch"],
                optimizer="AdamW" if recipe else None, selection="last" if recipe else None,
                batch_size=cfg["batch_size"] if recipe else None,
                micro_batch=(cfg["batch_size"] if method == "lp" else cfg["micro_batch"])
                if recipe else None, weight_decay=cfg["weight_decay"] if recipe else None,
                epochs=recipe["epochs"] if recipe else 0, lr=recipe["lr"] if recipe else None,
                lora=model.lora, parameters=model.counts, plot_per_class=cfg["plot_per_class"][ds],
                analysis=cfg["analysis"])


def execute(job, run_id, data, backbone):
    ds, method = run_id.split("_")[0], run_id.split("_")[-1]
    run = job.folder / run_id
    run.mkdir(parents=True, exist_ok=True)
    cfg, device = job.cfg, job.device
    binding = job.binding(run_id)
    marker = run / "binding.json"
    if marker.exists():
        require(load(marker) == binding, "incompatible partial run")
    else:
        require(not any(run.iterdir()), "unidentified run directory")
        dump(marker, binding)
    resumed = (run / "last.pt").exists()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model = Model(backbone, data.classes, method, cfg).to(device)
    before = model.frozen_digest()
    meta = describe(job, run_id, model, data)
    ids, labels = keys(data.val)
    selected = plot_ids(data.val, cfg["plot_per_class"][ds])
    require(len(ids) == job.lock["datasets"][ds]["n_val"], "wrong validation count")
    save_npz(run / "validation.npz", ids=ids, labels=labels, plot_ids=np.asarray(selected))

    def features(dataset):
        return extract(model, dataset, device, cfg, job.workers)

    history = []
    if method == "raw":
        main = features(data.val)
        repeat = features(data.val)
        meta["calibration"] = calibration(main, repeat)
        save_npz(run / "repeat.npz", **repeat)
    else:
        if method == "random":
            # Always use the fresh seeded network here, before loading any resumed state.
            initial = features(data.val)
            save_npz(run / "initial.npz", **initial)
            stats, _ = analysis.pair_stats(initial["features"], initial["labels"],
                                           cfg["analysis"]["block_size"])
            dump(run / "initial_stats.json", stats)
        history = fit(model, data, run, binding, cfg, device, job.workers)
        require(model.audit(cfg) == model.counts and before == model.frozen_digest(),
                "frozen backbone weights or buffers changed")
        if model.lora:
            require(all(torch.count_nonzero(p).item() for name, p in model.trainable().items()
                        if ".lora_B." in name), "an adapter never updated")
        main = features(data.val)  # independent, including LP after the last update
        predictions = predict(model, main, device, cfg)
        top1 = float((predictions["probabilities"].argmax(1) == main["labels"]).mean())
        require(top1 == history[-1]["val_top1"], "last validation does not reproduce")
        save_npz(run / "predictions.npz", **predictions)
        if method == "lp":
            np.save(run / "head.npy", model.head.weight.detach().cpu().numpy(), allow_pickle=False)
        if method in PAIRED:
            raw_id = job.packet + "_raw"
            raw_meta = verify_completed(job, raw_id)
            meta["reference"] = raw_id
            if method == "lp":
                raw = analysis.read_npz(job.folder / raw_id / "features.npz")
                diff = calibration(raw, main)
                tol = raw_meta["calibration"]
                within = diff["d0"] <= tol["epsilon_D"] and diff["n0"] <= tol["epsilon_N"]
                meta["lp_check"] = dict(drift=diff["d0"], relative_norm=diff["n0"],
                                        within_tolerance=within)
                if not within:
                    print("H2 outside tolerance: inspect and repeat independently before interpretation")
        meta["validation_top1"] = top1
        meta["last_train_top1"] = history[-1]["train_top1"]
        meta["last_train_loss"] = history[-1]["train_loss"]
        meta["final_test"] = final_test(model, data, run, cfg, device, job.workers)
        meta["n_test"] = len(data.test)
    save_npz(run / "features.npz", **main)
    for i, view in enumerate((data.aug1, data.aug2), 1):
        arrays = features(view)
        require(np.array_equal(arrays["ids"], ids) and np.array_equal(arrays["labels"], labels),
                "different input in augmented view")
        save_npz(run / f"view{i}.npz", ids=ids, features=arrays["features"])
    require(before == model.frozen_digest(), "evaluation mutated the frozen network")
    np.save(run / "feature_mean.npy", main["features"].mean(0), allow_pickle=False)
    meta["training_seconds"] = sum(entry["seconds"] for entry in history)
    meta["session_seconds"] = time.perf_counter() - start
    meta["peak_cuda_bytes"] = peak(device)
    if device.type == "cuda" and history:
        prior = [max(row["peak_cuda_bytes"], row["preparation_peak_bytes"]) for row in history]
        meta["peak_cuda_bytes"] = max(peak(device), max(prior))
    meta["resumed"] = resumed
    dump(run / "run.json", meta)
    files = {p.name: assets.file_hash(p) for p in run.iterdir() if p.is_file()
             and p.name != "complete.json" and p.suffix != ".tmp"}
    dump(run / "complete.json", {"binding": binding, "files": files})


def check_resume(job):
    """Validate the entire previous packet before doing any more work."""
    completed = set()
    found = False
    for run_id in job.runs:
        run = job.folder / run_id
        if not run.exists():
            continue
        marker = run / "binding.json"
        if not marker.is_file():
            require(not any(run.iterdir()), f"{run_id}: unidentified run directory")
            continue
        require(load(marker) == job.binding(run_id), f"{run_id}: incompatible partial run")
        found = True
        if (run / "complete.json").exists():
            verify_completed(job, run_id)
            completed.add(run_id)
    require(found, "no matching run to resume, check the original version, mode and private directory")
    return completed


def run_packet(job, resume=False):
    require(resume or not job.folder.exists(), "private packet already exists, inspect or use --resume")
    completed = check_resume(job) if resume else set()
    for ds, source in resources(job.packet):
        relevant = [i for i in job.runs if i.startswith(ds + "_") and i not in completed]
        if not relevant:
            continue
        if job.synthetic:
            from .smoke import sample_inputs, tiny_backbone
            data = sample_inputs(ds)
        else:
            data = load_inputs(ds, job.private, job.lock)
        for run_id in relevant:
            # Another worker may have finished this row during a long input scan.
            if (job.folder / run_id / "complete.json").exists():
                verify_completed(job, run_id)
                continue
            print("Starting", run_id, "(SYNTHETIC)" if job.synthetic else "", flush=True)
            if job.synthetic:
                backbone = tiny_backbone(source)
            else:
                backbone = assets.load_backbone(source, local_config(job.private, job.lock))
            if not resume:
                # A fresh invocation must never take over a partial row created meanwhile.
                (job.folder / run_id).mkdir(parents=True, exist_ok=False)
            execute(job, run_id, data, backbone)
            del backbone
        del data
