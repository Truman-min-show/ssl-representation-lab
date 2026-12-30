"""Packet definitions, reproducible source archives and release checks (stdlib only)."""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = {"cf": (100, 60), "im": (1000, 10)}  # (classes, validation examples per class)
WEIGHTS = ("mae", "simclr")
PAIRED = ("lp", "r8", "r16")
UPSTREAM = "Truman-min-show/ssl-representation-lab"


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan():
    """Use packets.json as the run order and reject an incomplete comparison."""
    table = load(ROOT / "packets.json")
    expected = {f"{d}_{w}": [f"{d}_{w}_{m}" for m in ("raw", *PAIRED)]
                for d in DATA for w in WEIGHTS}
    expected["random"] = ["im_random", "cf_random"]
    require({k: v["runs"] for k, v in table.items()} == expected, "invalid five-packet plan")
    return table


def resources(packet):
    if packet == "random":
        return [(ds, "random") for ds in ("im", "cf")]
    require(packet in plan(), "unknown packet")
    return [tuple(packet.split("_"))]


def settings():
    return load(ROOT / "config/experiment.json")


def versions(allow_compat=False):
    require(sys.version_info[:2] == (3, 11), "use Python 3.11 (docs/run.md)")
    # Only accept the two CUDA 11.8 builds as a pair. Other pins stay unchanged.
    compat = {"torch": "2.6.0+cu118", "torchvision": "0.21.0+cu118"}
    use_compat = allow_compat and all(metadata.version(k) == v for k, v in compat.items())
    for line in read(ROOT / "requirements.txt").splitlines():
        if "==" in line and not line.startswith("#"):
            name, version = line.split("==")
            if use_compat and name in compat:
                continue
            actual = metadata.version(name)
            require(actual.split("+")[0] == version, f"{line} required, found {actual}")


def check_node():
    # Fail before starting a long training job if the final validator cannot run.
    version = subprocess.check_output(["node", "--version"], text=True).strip()
    require(int(version.removeprefix("v").split(".")[0]) >= 22, "Node.js 22+ required")


def archives(destination=None):
    """Hash deterministic, uncompressed USTAR files. No self-referential lock or Git metadata."""
    core = {"train.py", "requirements.txt", "assets.py", "analysis.py", "hypotheses.md",
            "packets.json", "packet.example.json", "lock.example.json", "merge.mjs",
            "docs/protocol.md", "docs/sources.md", "docs/metrics.md", "docs/submit.md",
            "tools/im04/requirements.txt"}
    for folder, pattern in (("training", "*.py"), ("plots", "*.py"),
                            ("sources", "*.py"), ("config", "*.json"), ("tools/im04", "*.py")):
        core.update(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).glob(pattern))
    tests = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("*.py")}

    def archive(name, files):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for filename in sorted(files):
                path = ROOT / filename
                require(path.resolve() == path and path.is_file(), "unexpected source path")
                data = path.read_bytes().replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(filename)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / f"{name}.tar").write_bytes(stream.getvalue())
        return hashlib.sha256(stream.getvalue()).hexdigest()

    checks = {".gitignore", "check.mjs", "tests/aggregate.test.mjs", "tools/im04/reproduce.cmd"}
    return {"formula_sha256": archive("formula", core),
            "release_sha256": archive("release", core | tests | checks)}


def source_gaps(sources):
    missing = [f"{d} verified split" for d in DATA
               if not re.fullmatch("[0-9a-f]{64}", sources[d].get("split_sha256") or "")]
    for w in WEIGHTS:
        item = sources[w]
        if not (item.get("source") and item.get("revision") and
                re.fullmatch("[0-9a-f]{64}", item.get("sha256") or "")):
            missing.append(f"{w} checkpoint and revision")
    for k in ("cf", "mae", "im", "simclr"):
        link = sources[k].get("review") or ""
        group = f"https://github.com/{UPSTREAM}/"
        if not (link.startswith(group) or (k in WEIGHTS and link.startswith("https://huggingface.co/"))):
            missing.append(f"{k} public review")
    return missing


def expected_lock(destination=None):
    sources = load(ROOT / "config/sources.json")
    missing = source_gaps(sources)
    require(not missing, "release blocked (#13, #15): " + ", ".join(missing))
    cfg = settings()
    require((cfg["protocol"], cfg["seed"]) == ("pr1-v1", 42), "unexpected protocol or seed")
    return dict(protocol=cfg["protocol"], seed=cfg["seed"], **archives(destination),
                weights={w: sources[w]["sha256"] for w in WEIGHTS},
                datasets={d: dict(split_sha256=sources[d]["split_sha256"], n_val=c*n)
                          for d, (c, n) in DATA.items()})


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                   encoding="utf-8", stderr=subprocess.PIPE).strip()


def local_lock():
    """Check the release contents offline, including in a PR or an unpacked archive."""
    path = ROOT / "lock.json"
    require(path.is_file(), "no official lock.json in this checkout. See #13, use smoke or preflight")
    lock = load(path)
    require(lock == expected_lock(), "local code, formula or resource registry differs from lock")
    return lock


def published_lock():
    """A local candidate alone must never unlock training."""
    lock = local_lock()
    for remote in git("remote").splitlines():
        url = git("remote", "get-url", remote).removesuffix(".git")
        ssh = url.removeprefix("ssh://").removeprefix("git@")
        if url != f"https://github.com/{UPSTREAM}" and ssh not in (
                f"github.com:{UPSTREAM}", f"github.com/{UPSTREAM}"):
            continue
        ref = f"refs/remotes/{remote}/main"
        try:
            actual = json.loads(git("show", f"{ref}:lock.json"))
        except subprocess.CalledProcessError:
            continue
        require(actual == lock, "lock differs from upstream main")
        return lock, git("log", "-1", "--format=%H", ref, "--", "lock.json")
    raise ValueError("fetch the group main branch and its published lock first (docs/run.md)")
