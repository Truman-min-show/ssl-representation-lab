"""Synthetic filenames and bytes only. No access to actual ImageNet files."""
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from assets import partition
from sources import check_candidates
from sources.prepare_im import ordered_candidates, prepare, select_class


class MiniTest(unittest.TestCase):
    def test_selection_split_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            seen = set()
            for label in range(2):
                wnid = f"n{label:08d}"
                source = root / wnid
                source.mkdir()
                for number in reversed(range(120)):
                    data = f"{label}/{number}".encode()
                    (source / f"{wnid}_{number}.JPEG").write_bytes(data)
                ranked = ordered_candidates(source)
                # Two selected candidates have the same content under different IDs.
                (source / ranked[1]).write_bytes((source / ranked[0]).read_bytes())
                target = root / f"out{label}"
                self.assertEqual(select_class(source, target, seen), 120)
                names = {p.name for p in target.iterdir()}
                self.assertEqual(names, set(ranked[:101]) - {ranked[1]})
                records.extend((f"{wnid}/{n}", label, "fixture") for n in names)
            self.assertEqual(len(seen), 200)
            parts = partition(records)
            self.assertEqual(parts, partition(reversed(records)))
            for key, size in zip(("train", "val", "test"), (80, 10, 10)):
                for label in range(2):
                    self.assertEqual(sum(r[1] == label for r in parts[key]), size)
            self.assertEqual(sorted(sum(parts.values(), [])), sorted(records))

    def test_incomplete_or_wrong_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "n00000001"
            source.mkdir()
            (source / "n00000001_1.JPEG").write_bytes(b"one")
            with self.assertRaisesRegex(ValueError, "too few"):
                select_class(source, source.parent / "out", set())
            (source / "ILSVRC2012_val_00000001.JPEG").write_bytes(b"val")
            with self.assertRaisesRegex(ValueError, "training filenames"):
                ordered_candidates(source)
            with chdir(directory), self.assertRaisesRegex(ValueError, "outside"):
                prepare(source.parent)
            with chdir(directory), self.assertRaisesRegex(ValueError, "1000"):
                prepare(source)
            with chdir(directory):
                Path("private/im").mkdir(parents=True)
                with self.assertRaises(FileExistsError):
                    prepare(source.parent)

    def test_no_deserialization_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fixture"
            fake.write_bytes(b"not a published checkpoint")
            with patch.object(check_candidates, "em_state") as load:
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    check_candidates.check("em-simclr", fake)
                load.assert_not_called()
