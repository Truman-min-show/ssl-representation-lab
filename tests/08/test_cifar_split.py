"""Small CIFAR-format fixtures, including identical pixels with different labels."""
from collections import Counter
from hashlib import sha256
import unittest

from sources.cifar_split import clean_cifar


class CifarRepairTest(unittest.TestCase):
    def setUp(self):
        # A cross-split duplicate, a validation-only pair and a training-only pair.
        def records(part, entries):
            raw = [bytes([0, label]) + bytes([pixel])*3072 for label, pixel in entries]
            self.buffers[part] = b"".join(raw)
            return [(f"{part}/{i:05d}", r[1], sha256(r).hexdigest()) for i, r in enumerate(raw)]

        self.buffers = {}
        train = records("train", [(0, 1), (1, 2), (0, 3), (1, 4), (0, 5), (1, 5)])
        held = records("test", [(0, 6), (1, 6), (1, 1), (0, 7)])
        self.splits = dict(train=train, val=held[:2], test=held[2:])

    def test_preserves_records_and_quotas(self):
        before = self.splits
        result = clean_cifar(before, self.buffers)
        self.assertEqual(sorted(sum(before.values(), [])), sorted(sum(result.values(), [])))
        for key, rows in result.items():
            self.assertEqual(rows, sorted(rows))
            self.assertEqual(Counter(r[1] for r in rows), Counter(r[1] for r in before[key]))
        duplicate_ids = {"train/00000", "train/00004", "train/00005",
                         "test/00000", "test/00001", "test/00002"}
        self.assertEqual({r[0] for r in result["train"]}, duplicate_ids)
        self.assertIn(before["test"][1], result["test"])
        shuffled = {k: v[::-1] for k, v in reversed(before.items())}
        self.assertEqual(result, clean_cifar(shuffled, self.buffers))
        self.assertEqual(result, clean_cifar(result, self.buffers))

    def test_insufficient_same_label_donors(self):
        self.splits["train"].pop(1)
        with self.assertRaisesRegex(ValueError, "same-label"):
            clean_cifar(self.splits, self.buffers)
