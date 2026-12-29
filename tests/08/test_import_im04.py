"""No external data, network, model or training required."""
import csv
import hashlib
import io
import pickle
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sources import import_im04 as im04


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        (self.root / "source.json").write_bytes(b"{}")
        with tarfile.open(self.root / "images.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
            for label in (1, 0):
                for i, split in enumerate(("test", "train", "val", "train")):
                    sid = f"{split}/{label:04d}/s{label:02d}_{i:06d}.png"
                    data = sid.encode()
                    member = tarfile.TarInfo(sid)
                    member.size = len(data)
                    self.rows.append(dict(sample_id=sid, label=label, split=split, shard=label,
                                          row=i, offset=tar.offset+512, length=len(data),
                                          sha256=digest(data), rgb_sha256=digest(b"rgb"+data)))
                    tar.addfile(member, io.BytesIO(data))

    def fixture(self):
        with (self.root / "index.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)
        pins = {name: digest((self.root / name).read_bytes()) for name in im04.EXPECTED}
        return patch.multiple(im04, EXPECTED=pins, CLASSES=2,
                              PER_CLASS={"train": 2, "val": 1, "test": 1})

    def test_preserve_assignments_and_read_without_extraction(self):
        with self.fixture():
            index, images = im04.scan_im04(self.root)
        self.assertEqual(index["classes"], ["0000", "0001"])
        self.assertEqual(set(p.name for p in self.root.iterdir()), set(im04.EXPECTED))
        # Emulate sending the reader to a spawned worker.
        worker = pickle.loads(pickle.dumps(images))
        for split, rows in index["splits"].items():
            expected = sorted((r["sample_id"], r["label"], r["sha256"])
                              for r in self.rows if r["split"] == split)
            self.assertEqual(rows, expected)
            for sid, _, sha in rows:
                self.assertEqual(worker.read(sid, sha), sid.encode())
        images.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image changed"):
            images.read(sid, sha)

    def test_pins_and_split_counts(self):
        with self.fixture():
            with patch.object(im04, "CLASSES", 3), self.assertRaisesRegex(ValueError, "class counts"):
                im04.scan_im04(self.root)
            (self.root / "index.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "pinned"):
                im04.scan_im04(self.root)

    def test_reject_mixed_splits_bad_offsets_and_duplicates(self):
        for key, value, error in (("label", 0, "label"), ("split", "train", "split"),
                                  ("offset", 0, "archive"), ("length", 0, "archive"),
                                  ("rgb_sha256", self.rows[1]["rgb_sha256"], "repeated"),
                                  ("sha256", self.rows[1]["sha256"], "repeated")):
            with self.subTest(key=key), patch.dict(self.rows[0], {key: value}), self.fixture():
                with self.assertRaisesRegex(ValueError, error):
                    im04.scan_im04(self.root)
