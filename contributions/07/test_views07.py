"""07 的合成反例，仅验证指标实现。仓库根目录运行 python -m unittest discover -s contributions/07 -v。"""

import math
import unittest

from analysis import align, alignment, pair_stats


class ViewMetrics07(unittest.TestCase):
    def test_alignment_requires_id_pairing(self):
        # 两侧模长不同，第二侧交换 A、B。直接按行配对仍会得到合法范围内的 3。
        left = [(2, 0), (0, 3)]
        right = [(-4, 0), (5, 0)]
        self.assertEqual(alignment(left, right), 3)
        for order in (["A", "B"], ["B", "A"]):
            with self.subTest(order=order):
                a = align(order, ["A", "B"], left)
                b = align(order, ["B", "A"], right)
                # 归一化后，A 同向、B 正交，平方距离为 0 和 2。
                self.assertEqual(alignment(a, b), 1)

    def test_invalid_views(self):
        for ids in (["A", "A"], ["A", "C"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                align(["A", "B"], ids, [(1, 0), (0, 1)])
        with self.assertRaises(ValueError):
            alignment([(1, 0)], [(0, 0)])

    def test_uniformity_uneven_blocks(self):
        # 三个无序对的平方距离为 2、4、2。块长 2 留单行尾块，对所有核值的均值取对数。
        x = [(2, 0), (0, 3), (-4, 0)]
        expected = math.log((2 * math.exp(-4) + math.exp(-8)) / 3)
        for block in (1, 2, 3, 512):
            with self.subTest(block=block):
                metrics, counts = pair_stats(x, [0, 0, 1], block)
                self.assertEqual(tuple(counts), (1, 2))
                self.assertAlmostEqual(metrics["uniformity"], expected, places=12)

    def test_distinct_samples_with_identical_directions(self):
        # 前两张图单位化后重合，仍须保留这一对。只排除 i == j。
        x = [(2, 0), (3, 0), (-5, 0)]
        expected = math.log((1 + 2 * math.exp(-8)) / 3)
        for labels in ([0, 0, 1], [0, 1, 1]):
            with self.subTest(labels=labels):
                metrics, _ = pair_stats(x, labels, block=2)
                self.assertAlmostEqual(metrics["uniformity"], expected, places=12)
