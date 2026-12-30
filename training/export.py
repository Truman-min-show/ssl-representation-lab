"""Analyze sealed local files, run the group's validator, then copy only public evidence."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import analysis
import assets
from .protocol import PAIRED, ROOT, dump, fingerprint, load, require
from .runner import verify_completed


def learning_curve(run):
    """A local training diagnostic for 11. The public contract permits CSV only for curves."""
    import matplotlib.pyplot as plt

    rows = load(run / "history.json")
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    for key, label, color in (("train_top1", "Train", "#126977"), ("val_top1", "Validation", "#aa4927")):
        ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], color=color,
                marker="o", markersize=3, label=label)
    prefix = "Synthetic check | " if load(run / "run.json")["synthetic"] else ""
    ticks = sorted({1, len(rows), *range(5, len(rows)+1, 5)})
    ax.set(xlabel="Epoch", ylabel="Top-1 accuracy", title=prefix + run.name,
           xticks=ticks, xlim=(0.75, len(rows)+0.25), ylim=(0, 1.03))
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(run / "analysis_private" / "curve.png", dpi=160)
    plt.close(fig)


def analyze_run(job, run_id, stage):
    run = job.folder / run_id
    meta = verify_completed(job, run_id)
    method = run_id.split("_")[-1]
    require(meta["id"] == run_id and meta["lock_sha256"] == fingerprint(job.lock)
            and meta["mode"] == job.mode and meta["release_commit"] == job.release_commit
            and meta["synthetic"] == job.synthetic and meta["operator"] == job.operator,
            "metadata or provenance mismatch")
    reference = None
    if method in PAIRED:
        reference = job.folder / (job.packet + "_raw")
        require(meta["reference"] == reference.name, "wrong reference")
    validation = analysis.read_npz(run / "validation.npz")
    ids, _, labels = analysis.load_features(run)
    require(np.array_equal(analysis.align(ids, validation["ids"], validation["labels"]), labels),
            "wrong validation labels")
    token = assets.file_hash(run / "complete.json")[:16]
    archive = ("synthetic-" if job.synthetic else "") + f"{run_id}-{token}"
    n_val = job.lock["datasets"][run_id.split("_")[0]]["n_val"]
    config = dict(repo_root=stage, packet=job.packet, run_id=run_id, retained=archive,
                  n_val=n_val, validation_ids=validation["ids"], plot_ids=validation["plot_ids"],
                  seed=job.cfg["seed"], feature_dim=job.cfg["feature_dim"], **job.cfg["analysis"])
    result = analysis.analyze(run, reference, config)
    metrics = result["metrics"]
    require(set(metrics) == set(load(ROOT / "packet.example.json")["runs"][0]["metrics"]),
            "09 metric keys differ from the packet template")
    if method != "raw":
        require(metrics["top1"] == meta["validation_top1"], "validation and curve disagree")
        learning_curve(run)
    if method == "lp":
        require(abs(1 - metrics["paired_cos"] - meta["lp_check"]["drift"]) <= 1e-12,
                "inconsistent LP drift calculation")
    expected = {"run.json", "stats.csv", "spectrum.csv", "tsne.png", "umap.png"}
    if method != "raw":
        expected.add("curve.csv")
    if method == "lp":
        expected.add("head_spectrum.csv")
    folder = stage / "evidence" / job.packet / run_id
    paths = {(folder / name).relative_to(stage).as_posix() for name in expected}
    require(set(result["evidence"]) == paths and {p.name for p in folder.iterdir()} == expected,
            "unexpected evidence files")
    for path in folder.iterdir():
        require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 5*1024**2,
                "invalid or oversized evidence")
        if path.suffix == ".png":
            require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "invalid plot")
    return dict(id=run_id, n_val=n_val, **result)


def node_check(stage, packet=None):
    for name in ("packets.json", "packet.example.json", "merge.mjs"):
        shutil.copyfile(ROOT / name, stage / name)
    args = ["node", "merge.mjs"] + (["--only", packet] if packet else [])
    subprocess.run(args, cwd=stage, check=True)


def stage_packet(job, stage):
    """Stage under a temporary root. No writes to the checkout by this function."""
    require(job.mode == "run", "trial results belong in the private review directory")
    require(stage.resolve() != ROOT, "a private staging area is required")
    require(re.fullmatch(r"0[1-9]|1[01]", job.operator), "invalid operator")
    document = dict(packet=job.packet, operator=job.operator, lock=job.lock,
                    runs=[analyze_run(job, run_id, stage) for run_id in job.runs])
    dump(stage / "lock.json", job.lock)
    dump(stage / "inbox" / f"{job.packet}.json", document)
    node_check(stage, job.packet)
    dump(job.folder / "retained.json", {r["retained"]: r["id"] for r in document["runs"]})
    return document


def transfer(job, stage, root):
    """Publish only a previously checked packet. Do not overwrite edits or unrelated evidence."""
    require(not job.synthetic, "synthetic evidence cannot leave the temporary directory")
    require(job.mode == "run", "trial results cannot be transferred to inbox")
    result = Path("inbox") / f"{job.packet}.json"
    proofs = Path("evidence") / job.packet
    for rel in (result, proofs):
        require((root / rel).resolve() == root / rel, "unexpected output symlink")
    if (root / result).exists():
        require(load(root / result) == load(stage / result), "existing result differs")
    if (root / proofs).exists():
        def digests(folder):
            return {p.relative_to(folder): assets.file_hash(p) for p in folder.rglob("*")
                    if p.is_file()}
        require(digests(root / proofs) == digests(stage / proofs), "existing evidence differs")
    else:
        (root / proofs).parent.mkdir(parents=True, exist_ok=True)
        (stage / proofs).rename(root / proofs)
    (root / result).parent.mkdir(parents=True, exist_ok=True)
    if not (root / result).exists():
        (stage / result).rename(root / result)
    subprocess.run(["node", "merge.mjs", "--only", job.packet], cwd=root, check=True)


def export_packet(job):
    require(not job.synthetic, "use smoke for synthetic checks")
    scratch = ROOT / "private"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        stage = Path(tmp)
        stage_packet(job, stage)
        transfer(job, stage, ROOT)
