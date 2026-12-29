"""Read-only CIFAR audit: report aggregate overlaps, never sample IDs or per-image hashes."""
from collections import Counter, defaultdict
from itertools import combinations

import assets
from .protocol import require


def overlaps(groups):
    pairs = Counter()
    duplicate = cross = conflicting = cross_conflicting = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        duplicate += 1
        parts = sorted({split for split, _ in group}, key=assets.SPLITS.index)
        labels_differ = len({label for _, label in group}) > 1
        conflicting += labels_differ
        if len(parts) > 1:
            cross += 1
            cross_conflicting += labels_differ
            pairs.update(f"{a}/{b}" for a, b in combinations(parts, 2))
    return dict(unique=len(groups), duplicates=duplicate, conflicting=conflicting,
                across=cross, across_conflicting=cross_conflicting, split_pairs=dict(pairs))


def swap_budget(groups):
    """Count feasible same-label exchanges only. Never change the index or assign new IDs."""
    available, needed = Counter(), Counter()
    for rows in groups.values():
        if len(rows) == 1 and rows[0][0] == "train":
            available[rows[0][1]] += 1
        elif len(rows) > 1:
            needed.update(label for split, label in rows if split != "train")
    return {"same_label_exchanges": sum(needed.values()), "enough_singletons": needed <= available}


def summarize_cf(index, buffers):
    """Independently check the actual class balance and the bytes behind every sample."""
    pixels, records = defaultdict(list), defaultdict(list)
    seen = set()
    per_class = {}
    require(len(index["classes"]) == len(set(index["classes"])) == 100
            and set(index["splits"]) == set(assets.SPLITS), "unexpected CIFAR classes or splits")
    for split, rows in index["splits"].items():
        counts = Counter(row[1] for row in rows)
        expected = 480 if split == "train" else 60
        require(counts == dict.fromkeys(range(100), expected), f"CIFAR class imbalance: {split}")
        per_class[split] = counts[0]
        for sid, label, sha in rows:
            require(sid not in seen, "duplicate sample ID")
            seen.add(sid)
            part, number = sid.split("/")
            start = int(number)*3074
            row = buffers[part][start:start+3074]
            require(row[1] == label and assets.digest(row) == sha, "record mismatch")
            # The two label bytes must not hide identical images with different labels.
            pixels[assets.digest(row[2:])].append((split, label))
            records[sha].append((split, label))
    return dict(split_sha256=assets.digest(assets.encode(index)), unique_ids=len(seen),
                classes=len(index["classes"]), per_class=per_class,
                records=overlaps(records), pixels=overlaps(pixels),
                train_only_feasibility=swap_budget(pixels))


def require_clean_cf(report):
    """A review link cannot waive the pixel checks agreed in PR #15."""
    require(report["pixels"]["across"] == 0, "CIFAR pixels cross splits, see #15")
    require(report["train_only_feasibility"]["same_label_exchanges"] == 0,
            "CIFAR duplicate groups must stay in training, see #15")


def audit_cf(private):
    index, buffers = assets.scan("cf", private / "cf.tar.gz")
    require(assets.encode(index) == (private / "cf.json").read_bytes(),
            "index does not match archive")
    return summarize_cf(index, buffers)
