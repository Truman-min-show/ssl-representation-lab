"""Real, packet-local trials. Never issue a release lock or publish to the checkout."""
import platform
import subprocess
from importlib import metadata

import assets
from sources.import_im04 import EXPECTED
from .export import analyze_run
from .inputs import local_config
from .preflight import check_inputs
from .protocol import DATA, ROOT, archives, dump, git, load, read, require, resources, settings
from .runner import Job, run_packet


def manifest(packet, private):
    """Bind only this packet's resources. check_inputs then checks the actual files."""
    sources = load(ROOT / "config/sources.json")
    datasets, weights, provenance = {}, {}, {}
    for ds, source in resources(packet):
        if ds == "im":
            folder = private / "im04" / "imagenet-mini"
            require((folder / "images.tar").is_file() and
                    local_config(private, {})["roots"]["im"] == folder,
                    "trial requires the 04 archive in im04/imagenet-mini")
            provenance[ds] = dict(sources[ds], version="im04", files=EXPECTED)
        else:
            provenance[ds] = sources[ds]
        digest = assets.file_hash(private / f"{ds}.json")
        pinned = sources[ds].get("split_sha256")
        require(digest == pinned, f"{ds} index differs from the registered split")
        classes, val_per_class = DATA[ds]
        datasets[ds] = dict(split_sha256=digest, n_val=classes * val_per_class)
        if source != "random":
            item = sources[source]
            require(item.get("source") and item.get("sha256") and item.get("revision"),
                    f"missing {source} checkpoint provenance")
            weights[source] = item["sha256"]
            provenance[source] = item
    return dict(mode="trial", packet=packet, seed=settings()["seed"], sources=provenance,
                datasets=datasets, weights=weights, **archives())


def runtime():
    packages = [line.split("==")[0] for line in read(ROOT / "requirements.txt").splitlines()
                if "==" in line and not line.startswith("#")]
    return {"python": platform.python_version(), **{p: metadata.version(p) for p in packages}}


def run_trial(args, device):
    record = manifest(args.packet_id, args.private)
    versions = runtime()
    try:
        commit = git("rev-parse", "--verify", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        commit = "archive-" + record["release_sha256"]
    job = Job(args.packet_id, args.operator, record, commit, settings(),
              args.private, device, args.workers)
    review = job.folder / "review"
    require(review.resolve() == review, "unexpected trial output link")
    # Passing the local record enables the strict, non-preview input checks.
    check_inputs(job.packet, job.private, device, record)
    run_packet(job, args.resume)
    require(record == manifest(job.packet, job.private), "trial inputs or code changed")
    runs = [analyze_run(job, run_id, review) for run_id in job.runs]
    dump(review / "summary.json", dict(mode="trial", packet=job.packet, operator=job.operator,
                                      manifest=record, code_version=commit, config=job.cfg,
                                      versions=versions, runs=runs))
    print(f"Private trial only: {review.relative_to(job.private) / 'summary.json'}. "
          "No submission files written.")
