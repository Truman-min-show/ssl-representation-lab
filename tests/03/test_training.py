"""Real optimization on deterministic toy inputs. No external assets or formal results."""
import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import assets
from training import engine, runner
from training.export import transfer
from training.inputs import check_order, keys, plot_ids, verify_index
from training.model import Model, configure_device
from training.preflight import check_feature_io
from training.protocol import dump, load, settings
from training.runner import execute, verify_completed
from training.smoke import example, sample_inputs, tiny_backbone


def small_config():
    cfg = settings()
    cfg.update(feature_dim=16, blocks=1, batch_size=8, micro_batch=2, eval_batch=5,
               plot_per_class={"cf": 10, "im": 10})
    cfg["lp"]["epochs"] = cfg["random"]["epochs"] = cfg["lora"]["epochs"] = 2
    return cfg


def small_model(method):
    from timm.models.vision_transformer import VisionTransformer
    torch.manual_seed(5)
    backbone = (VisionTransformer(img_size=32, patch_size=16, embed_dim=16, num_heads=4,
                                  depth=1, num_classes=0) if method in ("r8", "r16")
                else nn.Sequential(nn.Flatten(), nn.Linear(3*32*32, 16)))
    return Model(backbone, 4, method, small_config())


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = configure_device("cpu")

    def setUp(self):
        self.cfg = small_config()
        self.data = sample_inputs("cf")

    def test_id_label_and_output_checks(self):
        data = self.data.val
        ids, labels = keys(data)
        for a, b in [(ids[::-1], labels), (ids, labels[::-1]), (ids[:-1], labels[:-1])]:
            with self.assertRaises(ValueError):
                check_order(data, a, b)
        model = small_model("raw")
        model.dim += 1
        with self.assertRaisesRegex(ValueError, "CLS"):
            engine.extract(model, data, self.device, self.cfg)

    def test_fixed_stratified_plot_ids(self):
        swapped = copy.copy(self.data.val)
        swapped.rows = list(reversed(self.data.val.rows))
        chosen = plot_ids(swapped, 3)
        self.assertEqual(chosen, plot_ids(self.data.aug2, 3))
        self.assertEqual(len(set(chosen)), 12)
        with self.assertRaises(ValueError):
            plot_ids(swapped, 11)

    def test_feature_export_round_trip_checks_ids_and_cleans_up(self):
        rows = self.data.val.rows[:5]
        x = np.arange(5*16, dtype=np.float32).reshape(5, 16)
        with tempfile.TemporaryDirectory() as folder:
            check_feature_io(folder, rows, x)
            with self.assertRaisesRegex(ValueError, "feature export mismatch"):
                check_feature_io(folder, rows[::-1], x)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_synthetic_thousand_class_index_and_plot_quota(self):
        # Only IDs and fingerprints, no real images or published split.
        classes = [f"demo{i:04}" for i in range(1000)]
        records = ((f"{name}/{j:03}", label, assets.digest(f"{label}/{j}".encode()))
                   for label, name in enumerate(classes) for j in range(100))
        splits = assets.partition(records)
        index = {"dataset": "im", "seed": 42, "classes": classes, "splits": splits}
        expected = {"split_sha256": assets.digest(assets.encode(index)), "n_val": 10_000}
        verify_index("im", index, expected)
        self.assertEqual([len(splits[k]) for k in assets.SPLITS], [80_000, 10_000, 10_000])
        chosen = plot_ids(SimpleNamespace(classes=classes, rows=splits["val"]),
                          settings()["plot_per_class"]["im"])
        self.assertEqual(len(set(chosen)), 2_000)
        self.assertEqual({i.split("/")[0] for i in chosen}, set(classes))
        with self.assertRaisesRegex(ValueError, "reviewed split"):
            verify_index("im", index, dict(expected, n_val=9999))
        test = splits["test"]
        test[0] = (*test[0][:2], splits["train"][0][2])
        with self.assertRaisesRegex(ValueError, "repeated ImageNet"):
            verify_index("im", index, expected)
        test[0] = splits["train"][0]
        with self.assertRaisesRegex(ValueError, "cross-split IDs"):
            verify_index("im", index, expected)

    def test_repeated_inference_tolerance(self):
        a = dict(ids=["a", "b"], labels=[0, 1], features=np.eye(2))
        self.assertEqual(engine.calibration(a, a), dict(d0=0, n0=0, epsilon_D=1e-6, epsilon_N=1e-6))
        b = dict(a, features=np.eye(2)[::-1] * 2)
        self.assertEqual(engine.calibration(a, b), dict(d0=1, n0=1, epsilon_D=2, epsilon_N=2))
        for field in ("ids", "labels"):
            with self.assertRaises(ValueError):
                engine.calibration(a, dict(a, **{field: a[field][::-1]}))

    def test_accumulation_including_partial_final_window(self):
        a, b = small_model("random"), small_model("random")
        for model, micro in ((a, 2), (b, 8)):
            opt = torch.optim.SGD(model.parameters(), lr=0.001)
            # 19 samples, so the last optimizer step actually sees 3 samples.
            engine.train_epoch(model, self.data.train, opt, 1, dict(self.cfg, micro_batch=micro),
                               self.device)
        for left, right in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)

    def test_lp_cache_freeze_and_independent_last_features(self):
        with tempfile.TemporaryDirectory() as td:
            run, model = Path(td), small_model("lp")
            inputs = torch.stack([self.data.val[0]["image"]])
            prediction = model.encode(inputs)
            head = model.head.weight.detach().clone()
            model.train()
            self.assertFalse(model.backbone.training)
            self.assertEqual(model.counts["head_trainable"], 68)
            engine.fit(model, self.data, run, "one", self.cfg, self.device, 0)
            self.assertTrue(torch.equal(model.encode(inputs), prediction))
            self.assertFalse(torch.equal(model.head.weight, head))
            self.assertIsNone(model.backbone[1].weight.grad)
            self.assertTrue((run / "train_cache.npz").exists())
            with self.assertRaisesRegex(ValueError, "LP cache"):
                engine.cached_features(run / "train_cache.npz", "two", model,
                                       self.data.train, self.device, self.cfg, 0)

    def test_real_peft_ranks_same_scaling_and_same_head(self):
        cfg = dict(settings(), blocks=1)
        x = self.data.train.images[:4]
        y = torch.arange(4)
        start = tiny_backbone("mae")(x).detach()
        lp = Model(tiny_backbone("mae"), 4, "lp", cfg)
        for rank in (8, 16):
            model = Model(tiny_backbone("mae"), 4, f"r{rank}", cfg)
            self.assertEqual(model.counts["backbone_trainable"], 4*768*rank)
            self.assertEqual(model.lora["scale"], 1)
            self.assertTrue(torch.equal(lp.head.weight, model.head.weight))
            self.assertTrue(torch.equal(start, model.encode(x)))
            before = model.frozen_digest()
            optimizer = torch.optim.AdamW(model.trainable().values(), lr=5e-4)
            nn.functional.cross_entropy(model.train()(x), y).backward()
            optimizer.step()
            self.assertEqual(before, model.frozen_digest())
            self.assertFalse(torch.equal(start, model.eval().encode(x)))
        with self.assertRaisesRegex(ValueError, "depth"):
            Model(tiny_backbone("mae"), 4, "r8", settings())

    def test_interrupted_resume_matches_continuous(self):
        save = engine.save_state

        def interrupt(*args):
            save(*args)
            raise InterruptedError

        for method in ("lp", "random", "r8", "r16"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                clean, resumed = Path(folder) / "a", Path(folder) / "b"
                clean.mkdir()
                resumed.mkdir()
                initial = small_model(method)
                history = engine.fit(initial, self.data, clean, "id", self.cfg, self.device, 0)
                with patch.object(engine, "save_state", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        engine.fit(small_model(method), self.data, resumed, "id", self.cfg, self.device, 0)
                with self.assertRaisesRegex(ValueError, "resume mismatch"):
                    engine.fit(small_model(method), self.data, resumed, "wrong", self.cfg, self.device, 0)
                final = small_model(method)
                continued = engine.fit(final, self.data, resumed, "id", self.cfg, self.device, 0)
                for a, b in zip(history, continued, strict=True):
                    for key in ("epoch", "train_loss", "train_top1", "val_top1"):
                        self.assertEqual(a[key], b[key])
                for a, b in zip(initial.parameters(), final.parameters(), strict=True):
                    self.assertTrue(torch.equal(a, b))

    def test_raw_and_lp_independent_passes_and_binding(self):
        with tempfile.TemporaryDirectory() as td:
            job = replace(example("cf_mae", Path(td), self.device), cfg=self.cfg)
            with patch.object(runner, "extract", wraps=engine.extract) as extract:
                for method in ("raw", "lp"):
                    execute(job, "cf_mae_" + method, self.data, small_model(method).backbone)
            # Two passes in raw and one after the LP update, excluding the internal fit cache.
            self.assertEqual(sum(call.args[1] is self.data.val for call in extract.call_args_list), 3)
            raw = verify_completed(job, "cf_mae_raw")
            lp = verify_completed(job, "cf_mae_lp")
            self.assertIsNone(raw["optimizer"])
            self.assertNotIn("final_test", raw)
            self.assertEqual(lp["reference"], "cf_mae_raw")
            self.assertTrue(lp["lp_check"]["within_tolerance"])
            self.assertEqual(lp["validation_top1"],
                             load(job.folder / "cf_mae_lp" / "history.json")[-1]["val_top1"])
            self.assertNotIn(str(Path(td)), str(lp))
            with self.assertRaisesRegex(ValueError, "different run context"):
                verify_completed(replace(job, operator="04"), "cf_mae_lp")

    def test_test_predictions_are_separate_and_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            run, model = Path(folder), small_model("random")
            engine.fit(model, self.data, run, "test", self.cfg, self.device, 0)
            result = engine.final_test(model, self.data, run, self.cfg, self.device, 0)
            self.assertEqual(load(run / "test.json")["n_test"], len(self.data.test))
            self.assertEqual(set(result), {"top1", "auc", "f1"})
            with patch.object(engine, "extract", side_effect=AssertionError):
                self.assertEqual(engine.final_test(model, self.data, run, self.cfg, self.device, 0), result)
            (run / "last.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "another epoch"):
                engine.final_test(model, self.data, run, self.cfg, self.device, 0)

    def test_synthetic_isolation_and_changed_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = example("cf_mae", root, self.device)
            with self.assertRaisesRegex(ValueError, "synthetic"):
                transfer(job, root, root)
            run_id = job.runs[0]
            path = job.folder / run_id
            dump(path / "complete.json", {"binding": job.binding(run_id), "files": {"run.json": "bad"}})
            dump(path / "run.json", {"id": run_id})
            with self.assertRaisesRegex(ValueError, "changed private artifact"):
                verify_completed(job, run_id)

    def test_transfer_is_repeatable_and_preserves_edits(self):
        # Minimal filesystem fixture, with no metrics, model, or actual checkout.
        job = SimpleNamespace(packet="cf_mae", synthetic=False, mode="run")
        with tempfile.TemporaryDirectory() as folder, patch("training.export.subprocess.run") as node:
            base = Path(folder).resolve()
            root, stage = base / "checkout", base / "stage"
            inbox = Path("inbox/cf_mae.json")
            proof = Path("evidence/cf_mae/cf_mae_raw/run.json")
            for _ in range(2):
                dump(stage / inbox, {"fixture": 1})
                dump(stage / proof, {"fixture": 2})
                transfer(job, stage, root)
                self.assertEqual(load(root / inbox), {"fixture": 1})
                self.assertEqual(load(root / proof), {"fixture": 2})
            node.assert_called_with(["node", "merge.mjs", "--only", job.packet], cwd=root, check=True)
            dump(root / proof, {"local_edit": 3})
            with self.assertRaisesRegex(ValueError, "evidence differs"):
                transfer(job, stage, root)
            dump(root / inbox, {"local_edit": 4})
            with self.assertRaisesRegex(ValueError, "result differs"):
                transfer(job, stage, root)
            self.assertEqual(load(root / proof), {"local_edit": 3})
            self.assertEqual(load(root / inbox), {"local_edit": 4})
            self.assertEqual(node.call_count, 2)
