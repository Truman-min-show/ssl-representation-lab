"""08: independent audit of the corrected CIFAR index against original bytes.

Run after python assets.py cf private/cf.tar.gz with CHECK08=1.
No model training, file writes or changes to the sampling protocol.
"""
import hashlib
import json
import os
import tarfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path


@unittest.skipUnless(os.getenv("CHECK08") and Path("private/cf.json").is_file(), "requires private CIFAR archive and index")
class CifarAudit(unittest.TestCase):
    def test_rgb_and_labels(self):
        raw = Path("private/cf.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "f45462086d69ec8931bb4c91c64684e1043e20621731f74d098c98e04ed634dc")
        index = json.loads(raw)
        with tarfile.open("private/cf.tar.gz", "r:gz") as archive:
            def read(name):
                return archive.extractfile("cifar-100-binary/" + name).read()
            data = {k: read(k + ".bin") for k in ("train", "test")}
            self.assertEqual(index["classes"], read("fine_label_names.txt").decode().splitlines())

        ids = set()
        groups = defaultdict(list)
        for split, quota in (("train", 480), ("val", 60), ("test", 60)):
            counts = Counter()
            for sid, label, sha in index["splits"][split]:
                self.assertNotIn(sid, ids)
                ids.add(sid)
                part, number = sid.split("/")
                start = int(number) * 3074
                row = data[part][start:start + 3074]
                self.assertEqual(len(row), 3074)
                self.assertEqual(row[1], label)
                self.assertEqual(hashlib.sha256(row).hexdigest(), sha)
                counts[label] += 1
                # Exclude both label bytes, including conflicting fine labels.
                groups[hashlib.sha256(row[2:]).digest()].append((split, label))
            self.assertEqual(counts, dict.fromkeys(range(100), quota))

        duplicates = [v for v in groups.values() if len(v) > 1]
        self.assertEqual((len(ids), len(groups), len(duplicates)), (60000, 59974, 26))
        self.assertEqual(sum(len({y for _, y in v}) > 1 for v in duplicates), 17)
        self.assertEqual({s for v in duplicates for s, _ in v}, {"train"})
