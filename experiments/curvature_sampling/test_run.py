import csv
import json
import math
from pathlib import Path
import unittest

import numpy as np

from cases import CASES
from run import CHECKPOINTS, GRID_SIZE, METRICS, Evaluator, sample
from selection import METHODS, menger, select


RESULTS = Path(__file__).resolve().parent / "results"


class Geometry(unittest.TestCase):
    def test_menger_circle_and_endpoint_copy(self):
        angles = np.array([0, 0.2, 0.6, 0.81, 1.0])
        points = 2 * np.column_stack((np.sin(angles), np.cos(angles)))
        np.testing.assert_allclose(menger(points), 0.5, atol=1e-13)
        curve = np.array([(0, 0), (1, 0), (2, 1), (3, 1), (4, 1)])
        k = menger(curve)
        self.assertEqual(k[0], k[1])
        self.assertEqual(k[-1], k[-2])
        self.assertEqual(k[-1], 0)
        self.assertAlmostEqual(k[1], 2 / math.sqrt(10))

    def test_scores_and_degenerate_fallback(self):
        points = np.array([(0.0, 0.0), (0.25, 0.125), (0.5, 0.25), (1.0, 0.5)])
        for method in ("C", "D", "E"):
            k, scores, pick, fallback = select(points, method, [0] * 4 if method == "E" else None)
            self.assertTrue(fallback)
            self.assertEqual(pick, 2)
            np.testing.assert_array_equal(k, np.zeros(4))
            np.testing.assert_array_equal(scores, [0.25, 0.25, 0.5])
        tied = np.array([(0, 0), (0.5, 0), (1, 0)])
        self.assertEqual(select(tied, "A")[2], 0)
        self.assertEqual(select(tied, "B")[2], 0)
        _, scores, pick, fallback = select(tied, "E", [0, 2, 6])
        np.testing.assert_array_equal(scores, [0.5, 1.0])
        self.assertEqual(pick, 1)
        self.assertFalse(fallback)

    def test_oracle_interface_and_analytic_derivatives(self):
        with self.assertRaises(ValueError):
            sample("A", None, lambda x: self.fail("Oracle used"), None, None, None)
        with self.assertRaises(ValueError):
            sample("E", None, None, None, None, None)
        for name, case in CASES.items():
            for x in (0.24, 0.46, 0.69):
                with self.subTest(case=name, x=x):
                    h = 1e-6
                    self.assertAlmostEqual((case.y(x + h) - case.y(x - h)) / (2*h),
                                           case.first(x), delta=2e-6)
                    self.assertAlmostEqual((case.first(x + h) - case.first(x - h)) / (2*h),
                                           case.second(x), delta=2e-4)
        self.assertAlmostEqual(CASES["circle"].curvature(0.87), 1 / 0.65)

    def test_scoring(self):
        evaluator = Evaluator(lambda x: x, 9)
        exact = np.array([(0, 0), (0.25, 0.25), (1, 1)])
        self.assertEqual(evaluator.score(exact), dict.fromkeys(METRICS, 0.0))
        offset = exact + [0, 1]
        result = evaluator.score(offset)
        for metric in METRICS:
            self.assertEqual(result[metric], 1)


class Artifacts(unittest.TestCase):
    def test_panel_and_event_replay(self):
        for name in ("replay.json", "events.jsonl", "checkpoints.csv"):
            if not (RESULTS / name).is_file():
                self.skipTest(f"02-A archive not generated: {RESULTS / name}")
        with (RESULTS / "replay.json").open(encoding="utf-8") as stream:
            replay = json.load(stream, parse_constant=lambda value: self.fail(value))
        self.assertEqual(list(replay), list(CASES))
        order = 0
        with (RESULTS / "events.jsonl").open(encoding="utf-8") as log:
            for case_id, case in CASES.items():
                panel = replay[case_id]
                self.assertEqual(len(panel["truth"]), GRID_SIZE)
                self.assertEqual(panel["formula"], case.formula)
                self.assertEqual(list(panel["runs"]), list(METHODS))
                for method in METHODS:
                    states = panel["runs"][method]
                    self.assertEqual(len(states), 121)
                    points, oracle = [], []

                    def next_event(kind):
                        nonlocal order
                        order += 1
                        event = json.loads(next(log))
                        self.assertEqual((event["order"], event["case"], event["method"], event["event"]),
                                         (order, case_id, method, kind))
                        return event

                    def add_probe(x, pick):
                        event = next_event("probe")
                        self.assertEqual(event["query"], len(points) + 1)
                        self.assertEqual(event["parent_pick"], pick)
                        self.assertEqual(event["x"], x)
                        self.assertEqual((x, event["y"]), case.probe(x))
                        self.assertNotIn(x, [point[0] for point in points])
                        index = len(points) if pick is None else pick + 1
                        points.insert(index, (x, event["y"]))
                        if method == "E":
                            self.assertEqual(event["oracle_k"], case.curvature(x))
                            oracle.insert(index, event["oracle_k"])
                        else:
                            self.assertIsNone(event["oracle_k"])

                    for i in range(9):
                        add_probe(i / 8, None)
                    prev = None
                    for n, state in enumerate(states, 9):
                        self.assertEqual(state["n"], n)
                        self.assertEqual(len(points), n)
                        self.assertEqual(list(zip(state["x"], state["y"])), points)
                        self.assertTrue(all(a < b for a, b in zip(state["x"], state["x"][1:])))
                        k, scores, pick, fallback = select(np.asarray(points), method, oracle or None)
                        self.assertEqual(state["k"], k.tolist())
                        self.assertEqual(state["scores"], scores.tolist())
                        self.assertEqual(state["fallback"], fallback)
                        self.assertEqual(state["pick"], pick if n < 129 else None)
                        self.assertEqual(state["oracle_queries"], n if method == "E" else 0)
                        self.assertEqual(state["haus"], max(state["forward"], state["backward"]))
                        self.assertEqual(state["ms"], state["query_ms"] + state["selection_ms"] + state["oracle_ms"])
                        if prev is not None:
                            self.assertGreaterEqual(state["ms"], prev["ms"])
                        self.assertEqual(state["gain"], {
                            key: prev[key] - state[key] if prev else None for key in METRICS
                        })
                        event = next_event("state")
                        for key in ("n", "pick", "fallback", *METRICS, "gain"):
                            self.assertEqual(event[key], state[key])
                        if n in CHECKPOINTS:
                            self.assertIn("fine", state)
                        if state["pick"] is not None:
                            add_probe((points[pick][0] + points[pick + 1][0]) / 2, pick)
                        prev = state
            self.assertEqual(log.read(), "")

        with (RESULTS / "checkpoints.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = {(case, method, n) for case in CASES for method in METHODS for n in CHECKPOINTS}
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            case, method, n = row["case"], row["method"], int(row["n"])
            expected.remove((case, method, n))
            state = replay[case]["runs"][method][n - 9]
            for metric in METRICS:
                self.assertEqual(float(row[metric]), state[metric])
                self.assertEqual(float(row[f"fine_{metric}"]), state["fine"][metric])
        self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
