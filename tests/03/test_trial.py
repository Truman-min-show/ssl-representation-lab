"""Check trial isolation and resource selection without training or downloading data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import assets
import train
from training import trial
from training.protocol import load


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.sources = load(trial.ROOT / "config/sources.json")
        self.sources["im"]["split_sha256"] = assets.digest(b"im")
        self.sources["cf"]["split_sha256"] = assets.digest(b"cf")
        self.enterContext(patch.object(trial, "load", return_value=self.sources))

    def im_fixture(self):
        folder = self.root / "im04" / "imagenet-mini"
        folder.mkdir(parents=True)
        (folder / "images.tar").touch()
        (self.root / "im.json").write_bytes(b"im")

    def test_cf_uses_registered_digest_and_selected_weight(self):
        path = self.root / "cf.json"
        path.write_bytes(b"cf")
        record = trial.manifest("cf_mae", self.root)
        self.assertEqual(record["weights"], {"mae": assets.MAE})
        self.assertEqual(set(record["datasets"]), {"cf"})
        path.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "registered split"):
            trial.manifest("cf_mae", self.root)
        self.sources["cf"]["split_sha256"] = None
        with self.assertRaisesRegex(ValueError, "registered split"):
            trial.manifest("cf_mae", self.root)

    def test_im_requires_archive_and_random_uses_both_indices_without_weights(self):
        with self.assertRaisesRegex(ValueError, "04 archive"):
            trial.manifest("im_mae", self.root)
        self.im_fixture()
        record = trial.manifest("im_simclr", self.root)
        self.assertEqual(record["weights"], {"simclr": assets.SIMCLR})
        self.assertEqual(record["datasets"], {"im": {"n_val": 10_000,
                                                       "split_sha256": assets.digest(b"im")}})
        (self.root / "cf.json").write_bytes(b"cf")
        record = trial.manifest("random", self.root)
        self.assertEqual(record["weights"], {})
        self.assertEqual(set(record["datasets"]), {"cf", "im"})
        self.sources["im"]["split_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "registered split"):
            trial.manifest("random", self.root)

    def test_private_cli_and_strict_preflight(self):
        self.im_fixture()
        args = ["trial", "--packet-id", "im_mae", "--operator", "06", "--resume",
                "--private", str(self.root)]
        with patch.object(train, "versions") as versions, patch.object(train, "check_node") as node, \
                patch.object(train, "published_lock") as lock, patch.object(trial, "git", return_value="abc"), \
                patch.object(trial, "runtime", return_value={"python": "3.11"}), \
                patch.object(trial, "check_inputs") as check, patch.object(trial, "run_packet") as run, \
                patch.object(trial, "analyze_run", side_effect=lambda job, rid, dest: {"id": rid}) as analyze:
            check.side_effect = ValueError("bad source")
            with self.assertRaisesRegex(ValueError, "bad source"):
                train.main(args)
            run.assert_not_called()
            check.side_effect = None
            train.main(args)
            job = run.call_args.args[0]
            run.assert_called_once_with(job, True)
            check.assert_called_with("im_mae", self.root, job.device, job.lock)
            versions.assert_called_with(allow_compat=True)
            node.assert_not_called()
            lock.assert_not_called()
            review = job.folder / "review"
            self.assertTrue(review.is_relative_to(self.root))
            self.assertTrue(all(c.args[2] == review for c in analyze.call_args_list))
            summary = load(review / "summary.json")
            self.assertEqual(summary["manifest"]["mode"], "trial")
            self.assertEqual(summary["code_version"], "abc")
            self.assertEqual([r["id"] for r in summary["runs"]], job.runs)
            self.assertFalse(any((self.root / p).exists() for p in ("inbox", "evidence", "lock.json")))
