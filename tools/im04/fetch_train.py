"""Download only the six pinned train shards. Never send credentials to a mirror."""
import hashlib
import time

import requests

REPO = "mlnomad/imagenet-1k-224"
REV = "d9e99f3b3b356abef801094154a0595729ac0818"
SHARDS = [
    ("data/train-00000-of-00033.parquet", 487881495, "ae3dc673d8e848ee1b55de8a639afd0002bf0f07b7a1973093548019b403076f"),
    ("data/train-00001-of-00033.parquet", 486910792, "1ce6833b19bd411a86787e619294186eda9e8c3637c98538efd5935664719630"),
    ("data/train-00002-of-00033.parquet", 484771662, "91243fb84677c1f2d3f1c60cc6a22a2844bde302b336140bec8cf5c276b058ee"),
    ("data/train-00003-of-00033.parquet", 488081174, "cfab48c7297c04ac7fc7d884e6525eee9e6357873f198ae69e64689dde12d170"),
    ("data/train-00004-of-00033.parquet", 485760010, "b0f56b3722b61d4235aef6bf64d6f5902943b38977c48a953c5a3c106c85c637"),
    ("data/train-00005-of-00033.parquet", 487016131, "4bed409aaa3933eb59244388e4be543b7bad773977e697f5c02bfa82772a87b7"),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, size, digest):
    part = path.with_suffix(".parquet.part")
    for attempt in range(6):
        start = part.stat().st_size if part.exists() else 0
        if start == size and sha(part) == digest:
            part.replace(path)
            return
        if start >= size:
            start = 0
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as r:
                if r.status_code in (401, 403, 404):
                    raise PermissionError(f"HTTP {r.status_code}: check source access and revision")
                r.raise_for_status()
                if r.status_code == 200:
                    start = 0
                elif (r.status_code != 206 or
                      r.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}"):
                    raise ValueError("Unexpected download range")
                with part.open("ab" if start else "wb") as f:
                    for block in r.iter_content(1024 * 1024):
                        f.write(block)
                        if f.tell() > size:
                            raise ValueError("Response exceeds pinned size")
            if part.stat().st_size == size and sha(part) == digest:
                part.replace(path)
                return
            print("Incomplete or invalid shard. Retrying", path.name)
        except requests.RequestException as exc:
            print("Transfer interrupted", path.name, type(exc).__name__)
        time.sleep(min(2**attempt, 15))
    raise OSError(f"Could not verify {path.name}. Rerun to resume.")


def fetch(cache, offline=False):
    cache.mkdir(parents=True, exist_ok=True)
    for name, size, digest in SHARDS:
        path = cache / name.split("/")[-1]
        if path.exists():
            if path.stat().st_size != size or sha(path) != digest:
                raise ValueError(f"Bad cached file: {path}. Move it aside and retry.")
        elif offline:
            raise FileNotFoundError(path)
        else:
            print("Downloading", name)
            download(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}", path, size, digest)
        print("Verified", path.name)
        yield path
