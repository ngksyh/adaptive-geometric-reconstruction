import json
from itertools import groupby
import unittest

import numpy as np

from verify import CASES, RESULTS, frame, restore
from selection import select
from heap_sampler import Sampler, segment_score


class LocalUpdates(unittest.TestCase):
    def test_endpoints_and_heap_updates_against_scan(self):
        case = CASES["s_curve"]
        initial = [case.probe(i / 8) for i in range(9)]
        for method in "ABCDE":
            with self.subTest(method=method):
                true_k = [case.curvature(x) for x, _ in initial] if method == "E" else None
                sampler = Sampler(initial, method, true_k)
                points = initial.copy()
                for _ in range(250):
                    k, scores, index, fallback = select(np.array(points), method, true_k)
                    decision = sampler.choose()
                    self.assertEqual(decision.left.x, points[index][0])
                    self.assertEqual(decision.right.x, points[index + 1][0])
                    self.assertEqual(decision.score, scores[index])
                    self.assertEqual(decision.fallback, fallback)
                    self.assertEqual(frame(sampler)["k"], k.tolist())
                    point = case.probe(decision.midpoint)
                    points.insert(index + 1, point)
                    node_k = None
                    if true_k is not None:
                        node_k = case.curvature(point[0])
                        true_k.insert(index + 1, node_k)
                    sampler.insert(decision, point, node_k)
                    self.assertLessEqual(len(sampler.scores), 3 * (sampler.size - 1) + 32)
                    self.assertLessEqual(len(sampler.widths), 3 * (sampler.size - 1) + 32)

    def test_zero_ties_and_stale_intervals(self):
        initial = [(0.0, 0.0), (0.5, 0.25), (1.0, 0.5)]
        for method in ("A", "B", "C", "D", "E", "F", "DT"):
            oracle = [0.0] * 3 if method == "E" else None
            sampler = Sampler(initial, method, oracle)
            first = sampler.choose()
            self.assertEqual((first.left.x, first.right.x), (0, 0.5))
            self.assertEqual(first.fallback, method not in ("A", "B"))
            sampler.insert(first, (0.25, 0.125), 0.0 if oracle else None)
            next_choice = sampler.choose()
            self.assertEqual((next_choice.left.x, next_choice.right.x), (0.5, 1))
            with self.assertRaises(ValueError):
                sampler.insert(first, (0.25, 0.125), 0.0 if oracle else None)

    def test_oracle_boundary_and_optional_scores(self):
        points = [(0, 0), (0.5, 0), (1, 0)]
        with self.assertRaises(ValueError):
            Sampler(points, "A", [0, 1, 2])
        with self.assertRaises(ValueError):
            Sampler(points, "E")
        sampler = Sampler(points, "E", [1, 9, 4])
        self.assertEqual(segment_score(sampler.head, sampler.head.right, "F"), 20.5)
        self.assertEqual(segment_score(sampler.head, sampler.head.right, "DT"), 1.0)
        self.assertEqual(sampler.choose().left.x, 0.5)


class Archives(unittest.TestCase):
    def test_saved_delta_restores_all_states(self):
        if not (RESULTS / "events.jsonl").is_file():
            self.skipTest(f"B0 archive not generated: {RESULTS / 'events.jsonl'}")
        with (RESULTS / "events.jsonl").open(encoding="utf-8") as stream:
            count = 0
            for (case_id, method), records in groupby(map(json.loads, stream),
                                                      lambda event: (event["case"], event["method"])):
                frames = list(restore(records))
                self.assertEqual(len(frames), 121)
                self.assertEqual(len(frames[-1]["x"]), 129)
                for x, y in zip(frames[-1]["x"], frames[-1]["y"], strict=True):
                    self.assertEqual(CASES[case_id].probe(x), (x, y))
                if method == "E":
                    self.assertEqual(frames[-1]["k"], [CASES[case_id].curvature(x) for x in frames[-1]["x"]])
                count += 1
        self.assertEqual(count, 40)


if __name__ == "__main__":
    unittest.main()
