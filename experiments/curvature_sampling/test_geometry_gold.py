"""Small exact fixtures recorded from the original 02-A numerical path."""
import unittest

import numpy as np

from geometry import chord_lengths, interpolate_segment, leftmost_max_index, triangle_change
from selection import menger, select


class GeometryGold(unittest.TestCase):
    def test_legacy_curvature_and_scores(self):
        points = np.array([(0,.25),(.125,.297),(.47,.71),(.84,.28),(1,.52)])
        expected_k = ["0x1.7f9abf38b7bbep+0", "0x1.7f9abf38b7bbep+0",
                      "0x1.611e61c717f3ap+1", "0x1.b5efee1f8f878p+1",
                      "0x1.b5efee1f8f878p+1"]
        expected_scores = {
            "B": ["0x1.117f844cd97a3p-3", "0x1.13870178fae6ep-1",
                  "0x1.2271c3098e3adp-1", "0x1.275de403e4e0dp-2"],
            "C": ["0x1.99d319ef4b7dcp-3", "0x1.253e5019a098fp+0",
                  "0x1.c0bedf40fe335p+0", "0x1.f94819a0394a7p-1"],
            "D": ["0x1.4ecaf8d09a34ep-3", "0x1.91fc8d193f579p-1",
                  "0x1.fe8f4cc435852p-1", "0x1.112b73585dd9ap-1"],
        }
        self.assertEqual([float(k).hex() for k in menger(points)], expected_k)
        for method, expected in expected_scores.items():
            _, scores, pick, fallback = select(points, method)
            self.assertEqual([float(s).hex() for s in scores], expected)
            self.assertEqual((pick, fallback), (2, False))

    def test_duplicate_collinear_and_left_tie(self):
        points = np.array([(0,0),(0,0),(.5,.25),(1,.5)])
        np.testing.assert_array_equal(menger(points), np.zeros(4))
        _, scores, pick, fallback = select(points, "D")
        np.testing.assert_array_equal(scores, [0,.5,.5])
        self.assertEqual((pick, fallback), (1, True))

    def test_scalar_arithmetic_and_exact_ties(self):
        self.assertEqual(interpolate_segment(.57,.17,.61,.84,.23).hex(), "0x1.88545d8917fecp-2")
        self.assertEqual(triangle_change(.84-.17,.137).hex(), "0x1.77f8ca8198f1dp-5")
        np.testing.assert_array_equal(chord_lengths(np.array([[3.,4.],[0.,0.]])), [5.,0.])
        self.assertEqual(leftmost_max_index(np.array([-np.inf,1.,1.])), 1)
        self.assertEqual(leftmost_max_index(np.array([1.,np.nextafter(1.,2.)])), 1)
