"""Small allocation tests without a saved B1 archive."""

from bisect import insort
import unittest

import numpy as np

from study import families, plan, sample, weights


class Allocation(unittest.TestCase):
    def test_seeded_case_definitions(self):
        first, second = list(families()), list(families())
        self.assertEqual(len(first), 48)
        for (key, formula, fn, target), (other, text, repeat, interval) in zip(first, second, strict=True):
            self.assertEqual((key, formula, target), (other, text, interval))
            np.testing.assert_array_equal(fn(np.array([.237, .714])), repeat(np.array([.237, .714])))
        self.assertEqual(first[8][0], "peak00")
        self.assertEqual(first[28][0], "wave00")

    def test_weights_and_flat_fallback(self):
        points = np.array([(0., 0.), (.5, 0.), (1., 0.)])
        np.testing.assert_array_equal(weights(points, "DT"), [0., 0.])
        picks = plan(points, "DT", 2)
        self.assertEqual([event[2] for event in picks], [.25, .75])
        self.assertTrue(all(event[-1] for event in picks))

    def test_sequential_and_batch_event_replay(self):
        for size in (1, 8):
            with self.subTest(batch=size):
                queries = []

                def probe(x):
                    queries.append(x)
                    return x, x*x

                initial, rounds, timing = sample(probe, "DT", size)
                self.assertEqual(len(rounds), 15)
                self.assertEqual(len(queries), 129)
                self.assertTrue(all(ms >= 0 for ms in timing))
                points = initial.copy()
                replayed = [x for x, _ in points]
                for group in rounds:
                    self.assertEqual(len(group), 8)
                    for start in range(0, 8, size):
                        visible = dict(points)
                        events = group[start:start+size]
                        for a, b, x, y, _, _, parts, rank, _, _ in events:
                            self.assertIn(a, visible)
                            self.assertIn(b, visible)
                            self.assertAlmostEqual(x, a+(b-a)*rank/parts)
                            self.assertEqual(y, x*x)
                            replayed.append(x)
                        for event in events:
                            insort(points, (event[2], event[3]))
                self.assertEqual(replayed, queries)
                self.assertEqual(len(set(replayed)), 129)


if __name__ == "__main__":
    unittest.main()
