"""Release checks. Only CHECK_IM04=1 reads real data, without running a model."""
import csv
import hashlib
import io
import os
import tarfile
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from training import export, runner
from training.inputs import plot_ids, verify_index
from training.protocol import ROOT, dump, expected_lock, fingerprint, load
from training.smoke import example


class PacketTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.job = example("cf_mae", self.root, torch.device("cpu"))

    def test_resume_needs_matching_work_in_the_original_folder(self):
        job = self.job
        with patch.object(runner, "execute", side_effect=AssertionError):
            for other in (job, replace(job, lock=dict(job.lock, mode="trial"))):
                with self.assertRaisesRegex(ValueError, "no matching run"):
                    runner.run_packet(other, resume=True)
                self.assertFalse(other.folder.exists())
            # A mismatched later row must stop the packet before earlier rows start.
            last = job.folder / job.runs[-1]
            dump(last / "binding.json", job.binding(job.runs[-1]))
            for other in (replace(job, operator="04"), replace(job, release_commit="another")):
                with self.assertRaisesRegex(ValueError, "incompatible partial"):
                    runner.run_packet(other, resume=True)
            dump(job.folder / job.runs[0] / "run.json", {"unidentified": True})
            with self.assertRaisesRegex(ValueError, "unidentified"):
                runner.run_packet(job, resume=True)

    def test_resume_runs_only_missing_rows_and_rechecks_finished_artifacts(self):
        job = self.job
        first = job.runs[0]
        # Simulate an interruption between raw and LP, then finish the same toy packet.
        from training.smoke import sample_inputs, tiny_backbone
        runner.execute(job, first, sample_inputs("cf"), tiny_backbone("mae"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            runner.run_packet(job)
        with patch.object(runner, "execute", wraps=runner.execute) as run:
            runner.run_packet(job, resume=True)
            self.assertEqual([call.args[1] for call in run.call_args_list], job.runs[1:])
        with patch.object(runner, "execute", side_effect=AssertionError):
            runner.run_packet(job, resume=True)
            (job.folder / first / "features.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed private artifact"):
                runner.run_packet(job, resume=True)

    def test_fresh_packet_does_not_take_over_a_row_started_during_loading(self):
        job = self.job
        marker = job.folder / job.runs[0] / "binding.json"

        def concurrent_start(source):
            dump(marker, "other-worker")

        with patch("training.smoke.tiny_backbone", side_effect=concurrent_start), \
                patch.object(runner, "execute", side_effect=AssertionError), \
                self.assertRaises(FileExistsError):
            runner.run_packet(job)
        self.assertEqual(load(marker), "other-worker")

    def test_trial_cannot_be_staged_or_transferred_as_a_formal_result(self):
        job = replace(self.job, lock=dict(self.job.lock, mode="trial"), synthetic=False)
        stage = self.root / "staging"
        with self.assertRaisesRegex(ValueError, "trial"):
            export.stage_packet(job, stage)
        with self.assertRaisesRegex(ValueError, "trial"):
            export.transfer(job, stage, self.root)
        self.assertFalse(stage.exists())
        self.assertFalse((self.root / "inbox").exists())

    def test_analysis_checks_run_mode_and_source_commit_before_reading_arrays(self):
        job = self.job
        rid = job.runs[0]
        meta = dict(id=rid, lock_sha256=fingerprint(job.lock), operator=job.operator,
                    mode=job.mode, release_commit=job.release_commit, synthetic=job.synthetic)
        for invalid in (dict(meta, mode="trial"), dict(meta, release_commit="another")):
            with patch.object(export, "verify_completed", return_value=invalid), \
                    self.assertRaisesRegex(ValueError, "provenance"):
                export.analyze_run(job, rid, self.root)


@unittest.skipUnless(os.environ.get("CHECK_IM04") == "1", "requires private im04 and im.json")
class RealArchiveTest(unittest.TestCase):
    def test_decoded_pixels_and_all_rows_match_the_adapted_index(self):
        folder = ROOT / "private/im04/imagenet-mini"
        index = load(ROOT / "private/im.json")
        verify_index("im", index, expected_lock()["datasets"]["im"])
        actual = {split: [] for split in ("train", "val", "test")}
        pixels = set()
        with (folder / "index.csv").open(encoding="utf-8", newline="") as rows, \
                tarfile.open(folder / "images.tar", "r:") as tar:
            for row, member in zip(csv.DictReader(rows), tar, strict=True):
                self.assertEqual((member.name, member.offset_data, member.size),
                                 (row["sample_id"], int(row["offset"]), int(row["length"])))
                data = tar.extractfile(member).read()
                sha = hashlib.sha256(data).hexdigest()
                self.assertEqual(sha, row["sha256"])
                with Image.open(io.BytesIO(data)) as image:
                    self.assertEqual(image.size, (224, 224))
                    rgb = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                self.assertEqual(rgb, row["rgb_sha256"])
                pixels.add(rgb)
                actual[row["split"]].append([member.name, int(row["label"]), sha])
        self.assertEqual(len(pixels), 100_000)
        self.assertEqual(actual, index["splits"])
        val = SimpleNamespace(rows=actual["val"], classes=index["classes"])
        labels = {sid: label for sid, label, _ in val.rows}
        selected = plot_ids(val, 2)
        self.assertEqual(len(set(selected)), 2_000)
        self.assertEqual(Counter(labels[sid] for sid in selected), dict.fromkeys(range(1_000), 2))
