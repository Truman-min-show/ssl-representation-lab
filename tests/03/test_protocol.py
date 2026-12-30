"""Fast protocol checks, including failure paths. No data files or GitHub access."""
import contextlib
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train
from training import protocol as p
from training.audit import overlaps, require_clean_cf, swap_budget


class ProtocolTests(unittest.TestCase):
    def test_compat_versions_must_match_as_a_pair(self):
        installed = dict(line.split("==") for line in p.read(p.ROOT / "requirements.txt").splitlines()
                         if "==" in line and not line.startswith("#"))
        with patch.object(p.metadata, "version", side_effect=installed.__getitem__):
            p.versions()
            p.versions(allow_compat=True)
            installed["torch"] = "2.6.0+cu118"
            with self.assertRaisesRegex(ValueError, "torch"):
                p.versions(allow_compat=True)
            installed["torchvision"] = "0.21.0+cu118"
            p.versions(allow_compat=True)
            with self.assertRaisesRegex(ValueError, "torch"):
                p.versions()
            for package, wrong in (("torch", "2.6.0+cpu"), ("torchvision", "0.21.0+cu124"),
                                   ("numpy", "0.0.0")):
                with self.subTest(package=package), patch.dict(installed, {package: wrong}):
                    with self.assertRaises(ValueError):
                        p.versions(allow_compat=True)

    def test_only_trial_and_preflight_enable_compat(self):
        packet = ["--packet-id", "im_mae"]
        selection = [*packet, "--operator", "06"]
        for action, args in (("preflight", packet), ("trial", selection), ("run", selection),
                             ("export", selection), ("candidate", []), ("smoke", []), ("device", [])):
            with self.subTest(action=action), patch.object(train, "published_lock", return_value=({}, "")), \
                    patch.object(p, "expected_lock"), patch.object(train, "versions", side_effect=StopIteration) as check:
                with self.assertRaises(StopIteration):
                    train.main([action, *args])
                check.assert_called_once_with(allow_compat=action in ("trial", "preflight"))

    def test_five_packets_and_eighteen_runs(self):
        table = p.plan()
        self.assertEqual(len(table), 5)
        self.assertEqual(len({r for entry in table.values() for r in entry["runs"]}), 18)
        for packet, entry in table.items():
            args = train.parse(["run", "--packet_id", packet, "--operator", entry["owner"]])
            self.assertEqual(args.packet_id, packet)
            self.assertFalse(args.resume)
        with contextlib.redirect_stderr(io.StringIO()):
            for packet, operator in (("other", "02"), ("random", "00"), ("cf_mae", "2")):
                with self.assertRaises(SystemExit):
                    train.parse(["run", "--packet-id", packet, "--operator", operator])

    def test_frozen_design(self):
        cfg = p.settings()
        self.assertEqual((cfg["seed"], cfg["feature_dim"], cfg["batch_size"]), (42, 768, 128))
        self.assertEqual(cfg["lp"], {"epochs": 30, "lr": 1e-3})
        self.assertEqual((cfg["lora"]["epochs"], cfg["lora"]["lr"]), (20, 5e-4))
        self.assertEqual((cfg["lora"]["scale"], cfg["random"]["epochs"]), (1, 30))
        self.assertEqual(cfg["batch_size"] % cfg["micro_batch"], 0)
        self.assertEqual(p.resources("random"), [("im", "random"), ("cf", "random")])

    def test_ustar_scope_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            digests = p.archives(path)
            self.assertEqual(digests, p.archives())
            for name in ("formula", "release"):
                archive = path / (name + ".tar")
                self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                                 digests[name + "_sha256"])
                with tarfile.open(archive) as tar:
                    names = tar.getnames()
                    self.assertEqual(names, sorted(names))
                    self.assertFalse(any(n.startswith(("private/", "evidence/", "inbox/"))
                                         for n in names))
                    self.assertNotIn("lock.json", names)
                    for n in ("training/model.py", "assets.py", "analysis.py", "hypotheses.md",
                              "config/experiment.json", "plots/visualize.py", "merge.mjs",
                              "tools/im04/fetch_train.py", "tools/im04/pack04.py",
                              "tools/im04/reproduce.py", "tools/im04/requirements.txt"):
                        self.assertIn(n, names)
                    for n in (".gitignore", "tests/aggregate.test.mjs", "tools/im04/reproduce.cmd"):
                        self.assertEqual(n in names, name == "release")
                    self.assertTrue(all(m.mtime == 0 for m in tar))

    def test_verify_lock_is_offline_and_detects_changed_code(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            lock = p.expected_lock(root)
            # Rebuild from the exact bytes in the freshly generated local archive.
            with tarfile.open(root / "release.tar") as tar:
                for member in tar:
                    path = root / member.name
                    self.assertTrue(path.resolve().is_relative_to(root))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(tar.extractfile(member).read())
            p.dump(root / "lock.json", lock)
            with patch.object(p, "ROOT", root), patch.object(p, "git", side_effect=AssertionError), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                train.main(["verify-lock"])
                self.assertIn(lock["release_sha256"], out.getvalue())
                (root / "tools/im04/pack04.py").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "local code"):
                    train.main(["verify-lock"])

    def test_no_local_lock_no_training(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(p, "ROOT", Path(folder)):
            with self.assertRaisesRegex(ValueError, "no official lock"):
                p.published_lock()

    def test_local_fork_cannot_certify_itself(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(p, "ROOT", Path(folder)):
            p.dump(Path(folder) / "lock.json", {"version": 1})
            with patch.object(p, "expected_lock", return_value={"version": 1}), \
                 patch.object(p, "git", side_effect=["origin", "https://github.com/test/fork"]):
                with self.assertRaisesRegex(ValueError, "fetch"):
                    p.published_lock()

    def test_published_lock_matches_the_checkout(self):
        lock = {"version": 1}
        with tempfile.TemporaryDirectory() as folder, patch.object(p, "ROOT", Path(folder)):
            p.dump(Path(folder) / "lock.json", lock)
            origin = ["upstream", "https://github.com/" + p.UPSTREAM + ".git"]
            with patch.object(p, "expected_lock", return_value=lock):
                with patch.object(p, "git", side_effect=[*origin, json.dumps(lock), "abc"]):
                    self.assertEqual(p.published_lock(), (lock, "abc"))
                with patch.object(p, "git", side_effect=[*origin, "{}"]):
                    with self.assertRaisesRegex(ValueError, "differs from upstream"):
                        p.published_lock()
                p.dump(Path(folder) / "lock.json", {"version": 2})
                with self.assertRaisesRegex(ValueError, "local code"):
                    p.published_lock()

    def test_source_review_is_required(self):
        sources = p.load(p.ROOT / "config/sources.json")
        sources["im"]["split_sha256"] = None
        sources["simclr"] = {"source": "unverified", "sha256": "f"*64}
        with patch.object(p, "load", return_value=sources):
            with self.assertRaisesRegex(ValueError, "im verified split.*simclr"):
                p.expected_lock()

    def test_preview_digest_cannot_be_used_for_release(self):
        sources = p.load(p.ROOT / "config/sources.json")
        sources["cf"] = {"preview_sha256": "a"*64, "split_sha256": None,
                         "review": f"https://github.com/{p.UPSTREAM}/pull/15"}
        self.assertIn("cf verified split", p.source_gaps(sources))
        sources["cf"].update(split_sha256="b"*64, review=None)
        self.assertIn("cf public review", p.source_gaps(sources))

    def test_cifar_duplicate_groups_must_be_training_only(self):
        for parts in (("train", "val"), ("val", "test"), ("train", "test"),
                      ("val", "val"), ("test", "test"), ("train", "train")):
            groups = {"dup": [(parts[0], 0), (parts[1], 1)]}
            report = {"pixels": overlaps(groups), "train_only_feasibility": swap_budget(groups)}
            with self.subTest(parts=parts):
                if parts == ("train", "train"):
                    require_clean_cf(report)
                else:
                    with self.assertRaisesRegex(ValueError, "#15"):
                        require_clean_cf(report)

    def test_pixel_groups_not_number_of_pairs(self):
        stats = overlaps({"x": [("train", 0), ("val", 0), ("val", 1)],
                          "y": [("train", 0), ("train", 0)], "z": [("test", 1)]})
        self.assertEqual(stats["unique"], 3)
        self.assertEqual(stats["duplicates"], 2)
        self.assertEqual(stats["across"], 1)
        self.assertEqual(stats["across_conflicting"], 1)
        self.assertEqual(stats["split_pairs"], {"train/val": 1})

    def test_exchange_requires_train_singletons_of_matching_labels(self):
        groups = {"dup": [("val", 1), ("test", 0)], "a": [("train", 0)], "b": [("train", 0)]}
        self.assertEqual(swap_budget(groups), {"same_label_exchanges": 2, "enough_singletons": False})
        groups["c"] = [("train", 1)]
        self.assertTrue(swap_budget(groups)["enough_singletons"])

    def test_node_checked_before_training(self):
        with patch.object(p.subprocess, "check_output", return_value="v20.10.0"):
            with self.assertRaisesRegex(ValueError, "22"):
                p.check_node()
        with patch.object(p.subprocess, "check_output", return_value="v22.0.0"):
            p.check_node()
