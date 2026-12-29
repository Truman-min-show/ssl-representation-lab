"""Keep identical CIFAR-100 pixels in training, preserving every fine-label quota."""
from collections import Counter, defaultdict
from hashlib import sha256


def clean_cifar(splits, buffers):
    """Repair the seed-42 partition without changing IDs, labels or record hashes."""
    pixels = {}
    for rows in splits.values():
        for sid, label, _ in rows:
            part, number = sid.split("/")
            start = int(number) * 3074
            row = buffers[part][start:start+3074]
            if sid in pixels or len(row) != 3074 or row[1] != label:
                raise ValueError("duplicate ID or invalid CIFAR record")
            pixels[sid] = sha256(row[2:]).digest()  # omit both label bytes
    counts = Counter(pixels.values())
    train = {r[0]: r for r in splits["train"]}
    donors = defaultdict(list)
    # Use the original partition's order, so filename prefixes do not bias selection.
    for sid in sorted(train, key=lambda s: (sha256(f"42/{s}".encode()).digest(), s), reverse=True):
        if counts[pixels[sid]] == 1:
            donors[train[sid][1]].append(sid)

    result = {"train": [], "val": [], "test": []}
    for key in ("val", "test"):
        for record in sorted(splits[key]):
            sid, label, _ = record
            if counts[pixels[sid]] > 1:
                if not donors[label]:
                    raise ValueError("missing same-label training singleton")
                train[sid] = record
                record = train.pop(donors[label].pop())
            result[key].append(record)
    result["train"] = list(train.values())
    return {key: sorted(rows) for key, rows in result.items()}
