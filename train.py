"""Shared experiment runner. See docs/run.md for data, dependencies and release status."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from training.protocol import (ROOT, archives, check_node, load, local_lock, plan, published_lock, require,
                               settings, source_gaps, versions)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("list", "show all packet IDs, owners and run order (stdlib only)"),
        ("digests", "compute archive hashes without issuing a lock"),
        ("verify-lock", "compare local sources and registry with lock.json (stdlib only)"),
        ("audit-cf", "check CIFAR IDs, label-bearing records and pixel overlap (stdlib only)"),
        ("smoke", "temporary synthetic end-to-end test, default all five packets"),
        ("device", "one synthetic step per method on a full-size ViT-B/16"),
        ("preflight", "check local assets and actual loaded CLS, no training"),
        ("candidate", "verify all sources and build a private lock candidate"),
        ("trial", "train one authorized packet with checked inputs for private review"),
        ("run", "preflight, train, test, analyze and export with the published lock"),
        ("export", "rebuild evidence from completed private runs, no training"),
    ):
        sub = actions.add_parser(name, help=help_text)
        if name in ("trial", "run", "export", "preflight", "smoke"):
            sub.add_argument("--packet-id", "--packet_id", choices=plan(), required=name != "smoke")
        if name in ("trial", "run", "export"):
            sub.add_argument("--operator", required=True, choices=[f"{i:02}" for i in range(1, 12)])
            sub.add_argument("--workers", type=int, default=0)
        if name in ("trial", "run", "export", "preflight", "candidate", "audit-cf"):
            sub.add_argument("--private", type=Path, default=ROOT / "private")
        if name not in ("list", "digests", "verify-lock", "audit-cf"):
            sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if name in ("trial", "run"):
            sub.add_argument("--resume", action="store_true", help="continue from the latest saved epoch")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.action == "list":
        for name, entry in plan().items():
            print(name, entry["owner"], *entry["runs"])
        sources = load(ROOT / "config/sources.json")
        print("Pending reviews:", source_gaps(sources) or "none")
        if not sources["cf"].get("review"):
            print("CIFAR split not released. Run audit-cf and compare with 08. See #15.")
        return
    if args.action == "digests":
        print(archives())
        return
    if args.action == "verify-lock":
        lock = local_lock()
        print("Local files and registry match lock.json:", lock["release_sha256"])
        print("No check of publication on main or private inputs. No training.")
        return
    if hasattr(args, "private"):
        args.private = args.private.resolve()
        if args.private.is_relative_to(ROOT):
            require(args.private.is_relative_to(ROOT / "private"), "use private/ or an external disk")
    if args.action == "audit-cf":
        from training.audit import audit_cf
        print(json.dumps(audit_cf(args.private), indent=2))
        return
    if args.action in ("run", "export"):
        lock, release = published_lock()
    if args.action in ("trial", "run", "export"):
        require(args.workers >= 0, "workers must be nonnegative")
    if args.action == "candidate":
        from training.protocol import expected_lock
        expected_lock()
    versions(allow_compat=args.action in ("trial", "preflight"))
    if args.action in ("smoke", "candidate", "run", "export"):
        check_node()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from training.model import configure_device
    device = configure_device(args.device)
    if args.action == "smoke":
        from training.smoke import smoke
        return smoke(args.packet_id, device)
    if args.action == "trial":
        from training.trial import run_trial
        return run_trial(args, device)
    from training.preflight import candidate, check_inputs, device_check
    if args.action == "device":
        return device_check(device)
    if args.action == "preflight":
        check_inputs(args.packet_id, args.private, device)
        print("Input preflight only. A published lock is required for run/export.")
        return
    if args.action == "candidate":
        return candidate(args.private, device)

    from training.export import export_packet
    from training.runner import Job, run_packet
    job = Job(args.packet_id, args.operator, lock, release, settings(),
              args.private, device, args.workers)
    if args.action == "run":
        check_inputs(job.packet, job.private, device, lock)
        run_packet(job, args.resume)
    require(published_lock() == (lock, release), "release changed, inspect before exporting")
    export_packet(job)
    owner = plan()[job.packet]["owner"]
    print(f"Verified {job.packet}. Add findings/{owner}.md, review the evidence, then run node check.mjs.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Stopped: {exc}")
