"""Synthetic fixtures only: run python -m unittest discover -s tests/09 -v."""
import tempfile
import unittest
import importlib.util
import json
from pathlib import Path
import numpy as np
from analysis import analyze, KEYS, align, alignment, pair_stats, paired_cosine, spectrum, overlap, e_at, classification


class AnalysisTest(unittest.TestCase):
    def test_tetrahedron_uniformity(self):
        x = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
        for block in (1, 2, 3, 8):
            m, counts = pair_stats(x, [0,0,1,1], block)
            self.assertAlmostEqual(m["uniformity"], -16/3, places=12)
            self.assertAlmostEqual(m["intra_l2"], np.sqrt(8/3))
            self.assertAlmostEqual(m["inter_cos"], 4/3)
            np.testing.assert_array_equal(counts, [2,4])

    def test_hand_distances(self):
        x = np.array([[1.,0],[2,0],[0,1],[0,2]])
        m, _ = pair_stats(x, [0,0,1,1], 3)
        self.assertAlmostEqual(m["norm_mean"], 1.5)
        self.assertAlmostEqual(m["intra_l2"], 1)
        self.assertAlmostEqual(m["inter_l2"], (np.sqrt(2)+2*np.sqrt(5)+np.sqrt(8))/4)
        self.assertAlmostEqual(m["intra_cos"], 0)
        self.assertAlmostEqual(m["inter_cos"], 1)
        self.assertAlmostEqual(m["uniformity"], np.log((2+4*np.exp(-4))/6))

    def test_alignment_and_ids(self):
        i = ["a","b"]
        x = np.eye(2)
        reordered = align(i, ["b","a"], x[::-1])
        np.testing.assert_array_equal(reordered, x)
        self.assertAlmostEqual(alignment(x, reordered), 0)
        self.assertAlmostEqual(alignment(x, -x), 4)
        for bad in (["a"], ["a","c"], ["a","a"], ["a","b","c"]):
            with self.assertRaises(ValueError):
                align(i, bad, np.zeros((len(bad),2)))

    def test_block_equivalence(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(23, 12))
        y = np.arange(23)%3
        expect, _ = pair_stats(x,y,100)
        for block in (1,4,9):
            actual, _ = pair_stats(x,y,block)
            for k in expect:
                self.assertAlmostEqual(actual[k], expect[k], places=12)

    def test_spectrum_and_overlap(self):
        spec = spectrum(np.diag([3.,4.]), center=False)
        self.assertAlmostEqual(e_at(spec,1), 16/25)
        self.assertAlmostEqual(e_at(spec,10), 1)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(32,12))
        self.assertAlmostEqual(overlap(spectrum(x), spectrum(x[::-1])), 1)
        with self.assertRaises(ValueError):
            overlap(spec, spec)

    def test_cosine_memmap(self):
        x = np.eye(3)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"cos.npy"
            self.assertAlmostEqual(paired_cosine(x,x,p,2),1)
            np.testing.assert_allclose(np.load(p),np.eye(3))
            self.assertAlmostEqual(paired_cosine(x,-x,p,1),-1)

    def test_classification(self):
        y = np.array([7,7,9,9])
        p = np.array([[.1,.9],[.3,.7],[.9,.1],[.6,.4]])
        m = classification(y,p,[9,7])
        self.assertEqual(m,dict(top1=1.,auc=1.,f1=1.))
        with self.assertRaises(ValueError):
            classification(y,p,[0,1])
        with self.assertRaises(ValueError):
            classification(y,p*2,[9,7])

    def test_degenerate_input(self):
        for bad in (np.zeros((4,2)), np.full((4,2), np.nan)):
            with self.assertRaises(ValueError):
                pair_stats(bad,[0,0,1,1])
        with self.assertRaises(ValueError):
            pair_stats(np.eye(3),[0,0,0])
        with self.assertRaises(ValueError):
            spectrum(np.ones((4,3)))

    def test_plots_smoke(self):
        from plots.visualize import stats_plot, spectrum_plot, tsne_coords, _scatter
        x = np.random.default_rng(2).normal(size=(40,12))
        y = np.arange(40)%4
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            stats_plot(pair_stats(x,y)[0], p/"stats.png")
            spectrum_plot(spectrum(x), p/"spec.png", "Synthetic")
            _scatter(tsne_coords(x, perplexity=5), y, p/"tsne.png", "Synthetic")
            for f in p.glob("*.png"):
                self.assertTrue(f.read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(len(list(p.glob("*.png"))), 3)

    @unittest.skipUnless(importlib.util.find_spec("umap"), "umap-learn is not installed")
    def test_full_lp_pipeline(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(40,12))
        y = np.arange(40)%4
        ids = np.array([f"s{i:03}" for i in range(40)])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run, ref = root/"private"/"cf_mae_lp", root/"private"/"cf_mae_raw"
            for d in (run,ref):
                d.mkdir(parents=True)
                np.savez(d/"features.npz", ids=ids[::-1], labels=y[::-1], features=x[::-1])
                (d/"run.json").write_text(json.dumps({"id": d.name}),encoding="utf-8")
            np.savez(run/"view1.npz", ids=ids, features=x)
            np.savez(run/"view2.npz", ids=ids[::-1], features=x[::-1])
            probs = np.eye(4)[y]
            np.savez(run/"predictions.npz", ids=ids, probabilities=probs, class_ids=np.arange(4))
            np.save(run/"head.npy", rng.normal(size=(4,12)))
            (run/"curve.csv").write_text("epoch,train_top1,val_top1\n1,1,1\n",encoding="utf-8")
            cfg = dict(repo_root=str(root), packet="cf_mae", run_id=run.name,
                       retained="synthetic", n_val=40, validation_ids=ids, feature_dim=12,
                       plot_ids=ids, tsne_perplexity=5, umap_neighbors=5)
            public = root/"evidence"/"cf_mae"/run.name
            public.mkdir(parents=True)
            # A rerun must also clean the obsolete public diagnostics.
            diagnostic_pngs = {"stats.png", "spectrum.png", "head_spectrum.png"}
            for name in diagnostic_pngs:
                (public/name).write_bytes(b"legacy")
            result = analyze(run,ref,cfg)
            self.assertEqual(set(result["metrics"]),set(KEYS))
            self.assertAlmostEqual(result["metrics"]["paired_cos"],1)
            self.assertAlmostEqual(result["metrics"]["overlap10"],1)
            self.assertAlmostEqual(result["metrics"]["alignment"],0)
            self.assertTrue(all((root/p).is_file() for p in result["evidence"]))
            private = run/"analysis_private"
            self.assertTrue((private/"paired_cosine.npy").is_file())
            expected_public_pngs = {"tsne.png", "umap.png"}
            self.assertEqual({p.name for p in public.glob("*.png")}, expected_public_pngs)
            self.assertEqual({Path(p).name for p in result["evidence"] if Path(p).suffix == ".png"}, expected_public_pngs)
            self.assertEqual({p.name for p in private.glob("*.png")}, diagnostic_pngs)
            expected_public = expected_public_pngs | {"stats.csv", "spectrum.csv", "head_spectrum.csv", "curve.csv", "run.json"}
            self.assertEqual({p.name for p in public.iterdir()}, expected_public)
            self.assertEqual(set(result["evidence"]), {(public/name).relative_to(root).as_posix() for name in expected_public})
            for png in list(public.glob("*.png")) + list(private.glob("*.png")):
                self.assertTrue(png.read_bytes().startswith(b"\x89PNG"))
            json.dumps(result,allow_nan=False)


if __name__ == "__main__":
    unittest.main()
