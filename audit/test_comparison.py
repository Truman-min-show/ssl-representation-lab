"""Regression checks for the independent report. Run from the repository root."""
import math
import unittest
from collections import Counter
from pathlib import Path
from statistics import fmean

from compare import COLUMNS, RANK_COLUMNS, check_pairs, compilation, formatted
from verify_validation import DATA, PLAN, read, rows, verdict


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.ranks, _ = compilation()
        cls.by_id = {r["id"]: r for r in cls.data}
        cls.pairs = rows(Path("audit/test-pairs.csv"))

    def test_separate_roles(self):
        self.assertEqual(len(self.data), 18)
        expected = [rid for packet in PLAN.values() for rid in packet["runs"]]
        self.assertEqual(list(self.by_id), expected)
        self.assertEqual(Counter(rid.split("_")[-1] for rid in expected),
                         {"lp": 4, "raw": 4, "r8": 4, "r16": 4, "random": 2})
        for rid, row in self.by_id.items():
            method = rid.rsplit("_", 1)[1]
            self.assertEqual("test_top1" in row, method != "raw")
            self.assertEqual("drift" in row, method not in ("random", "raw"))
            self.assertEqual("head_k90" in row, method == "lp")
            self.assertEqual(Path(row["evidence"]).name, rid)
            self.assertEqual(read(Path(row["evidence"]) / "run.json")["id"], rid)

    def test_recomputed_tables(self):
        for filename, cols, table in [("observed.csv", COLUMNS, self.data),
                                      ("rank.csv", RANK_COLUMNS, self.ranks)]:
            self.assertEqual((Path("audit") / filename).read_text(encoding="utf-8"),
                             formatted(cols, table))

    def test_spectral_cutoffs(self):
        for row in self.data:
            base = Path(row["evidence"])
            for prefix, filename in (("feat", "spectrum.csv"), ("head", "head_spectrum.csv")):
                if prefix+"_k90" not in row:
                    continue
                energies = [float(x["singular_value"])**2 for x in rows(base/filename)]
                total = math.fsum(energies)
                k = row[prefix+"_k90"]
                self.assertLess(math.fsum(energies[:k-1]), .9*total)
                self.assertGreaterEqual(math.fsum(energies[:k]), .9*total)

    def test_epochs_and_rank_direction(self):
        self.assertEqual(len(self.ranks), 4)
        for pair in self.ranks:
            small, large = (self.by_id[pair[tag]] for tag in ("r8", "r16"))
            curves = []
            for row in (small, large):
                history = rows(Path(row["evidence"]) / "curve.csv")
                curves.append([float(epoch["val_top1"]) for epoch in history])
            delta = [b-a for a, b in zip(*curves, strict=True)]
            self.assertEqual(len(delta), 20)
            self.assertAlmostEqual(delta[-1], pair["delta_val_top1"])
            self.assertAlmostEqual(fmean(delta[-5:]), pair["delta_val_last5"])
            self.assertEqual(sum(d < -1e-12 for d in delta), pair["epochs_r8_ahead"])
            self.assertEqual(sum(d > 1e-12 for d in delta), pair["epochs_r16_ahead"])
            self.assertEqual(sum(abs(d) < 1e-12 for d in delta), pair["epochs_tied"])
            # Drift is 1 minus the paired cosine, so the subtraction order flips.
            movement = small["paired_cos"]-large["paired_cos"]
            self.assertAlmostEqual(pair["delta_drift"], movement)
            self.assertEqual(pair["h4"], verdict(movement, pair["eps_d"]))

    def test_tolerance_boundaries(self):
        for x in (0., -1e-6, 1e-6):
            self.assertEqual(verdict(x), "证据不足")
        self.assertEqual(verdict(math.nextafter(1e-6, math.inf)), "支持")
        self.assertEqual(verdict(math.nextafter(-1e-6, -math.inf)), "反驳")

    def test_pairing_margins(self):
        for r in self.pairs:
            p = r["packet"]
            classes, samples, _ = DATA[p[:2]]
            small, large = (self.by_id[p+"_"+tag]["test_top1"] for tag in ("r8", "r16"))
            net = int(r["r16_only"])-int(r["r8_only"])
            self.assertEqual(round((large-small)*classes*samples), net)

    def test_reject_misassigned_counts(self):
        # Keep the total unchanged but move one image to the other model's column.
        altered = [dict(r) for r in self.pairs]
        r = altered[0]
        r["r8_only"] = str(int(r["r8_only"])+1)
        r["r16_only"] = str(int(r["r16_only"])-1)
        with self.assertRaises(ValueError):
            check_pairs(self.data, altered)
        with self.assertRaises(ValueError):
            check_pairs(self.data, self.pairs[1:]+[self.pairs[-1]])


if __name__ == "__main__":
    unittest.main()
