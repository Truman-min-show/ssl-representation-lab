import os
import unittest
from pathlib import Path
from unittest.mock import patch
import assets as a


class Checks(unittest.TestCase):
    def test_partition(self):
        rows = [(f"{c}/{i}", c, str(i)) for c in range(3) for i in range(100)]
        parts = a.partition(rows)
        self.assertEqual(parts, a.partition(reversed(rows)))
        self.assertEqual(sorted(sum(parts.values(), [])), sorted(rows))
        for key, n in zip(a.SPLITS, (80, 10, 10)):
            for c in range(3):
                self.assertEqual(sum(row[1] == c for row in parts[key]), n)
        with self.assertRaises(ValueError):
            a.partition(rows + rows[:1])

    def test_unverified(self):
        for name in ["simclr", "mae"]:
            with self.assertRaises(ValueError):
                a.load_backbone(name, {"weights": {name: "0"*64}})
        with self.assertRaises(ValueError):
            a.scan("im", Path("tests/08"))

    def test_simclr_rejects_wrong_bytes_before_loading(self):
        config = {"weights": {"simclr": a.SIMCLR}, "paths": {"simclr": __file__}}
        with patch.object(a, "slip_state") as read:
            with self.assertRaisesRegex(ValueError, "differs from lock"):
                a.load_backbone("simclr", config)
            read.assert_not_called()

    @unittest.skipUnless(os.getenv("CHECK_SIMCLR"), "optional real SimCLR")
    def test_simclr(self):
        import torch
        path = os.environ["CHECK_SIMCLR"]
        if path == "1":
            path = "private/simclr_base_25ep.pt"
        model = a.load_backbone("simclr", {"weights": {"simclr": a.SIMCLR},
                                          "paths": {"simclr": path}})
        self.assertFalse(model.training)
        self.assertEqual(model.num_classes, 0)
        with torch.inference_mode():
            x = torch.linspace(0, 1, 2*3*224*224).reshape(2, 3, 224, 224)
            tokens = model.forward_features(x)
            self.assertEqual(tuple(tokens.shape), (2, 197, 768))
            self.assertTrue(torch.isfinite(tokens).all())
            self.assertTrue(torch.equal(tokens[:, 0], model(x)))

    @unittest.skipUnless(os.getenv("CHECK08"), "optional real files")
    def test_cifar(self):
        path = Path("private/cf.tar.gz")
        index, _ = a.scan("cf", path)
        self.assertEqual([len(index["splits"][s]) for s in a.SPLITS], [48000, 6000, 6000])
        config = {"roots": {"cf": path}, "datasets": {"cf": {
            "split_sha256": a.digest(a.encode(index)), "n_val": 6000}}}
        ds = a.build_dataset("cf", "val", "eval", config)
        self.assertEqual(tuple(ds[0]["image"].shape), (3, 224, 224))
        self.assertTrue(ds[0]["image"].equal(ds[0]["image"]))
        ds.view = "aug1"
        x = ds[0]["image"]
        self.assertTrue(x.equal(ds[0]["image"]))
        ds.view = "aug2"
        self.assertFalse(x.equal(ds[0]["image"]))
        config["datasets"]["cf"]["split_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            a.build_dataset("cf", "val", "eval", config)

    @unittest.skipUnless(os.getenv("CHECK08"), "optional CPU ViT")
    def test_random(self):
        self.assertEqual(a.load_backbone("random", {}).num_features, 768)

    @unittest.skipUnless(os.getenv("CHECK_MAE"), "optional real MAE")
    def test_mae(self):
        model = a.load_backbone("mae", {"weights": {"mae": a.MAE},
                                       "paths": {"mae": "private/mae.safetensors"}})
        self.assertEqual(model.num_features, 768)
