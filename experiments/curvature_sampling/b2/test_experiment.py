import json
import unittest

import numpy as np

from experiment import (
    B1, BASE, Evaluator, assess, baseline, choose_interval, families,
    interior_coordinate, run_policy, weights,
)


class B2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((B1 / "replay.json").read_text("utf8"))["cases"]
        cls.cases = {key: height for key, _, height, _ in families()}

    def test_unrepresentable_intervals_never_win(self):
        left = float(np.nextafter(0.5, 0.0))
        right = float(np.nextafter(0.5, 1.0))
        points = np.array([[left, 0], [0.5, 0], [right, 0], [0.75, 0], [1, 0]])
        i, score, fallback = choose_interval(points, np.array([10., 9., 0., 0.]))
        self.assertEqual((i, score, fallback), (3, 0.25, True))
        i, score, fallback = choose_interval(points, np.array([10., 9., 2., 2.]))
        self.assertEqual((i, score, fallback), (2, 2, False))
        after_right = np.nextafter(right, 1.)
        self.assertEqual(interior_coordinate(0.5, after_right, 0.25), right)
        with self.assertRaises(ArithmeticError):
            interior_coordinate(0.5, right, 0.5)

    def check_trajectory(self, case, code, seed):
        height = self.cases[case]
        observed = []

        def probe(x):
            point = x, float(height(x))
            observed.append(point)
            return point

        rounds, timing = run_policy(probe, code, seed)
        self.assertEqual(len(observed), 129)
        self.assertEqual(len({x for x, _ in observed}), 129)
        self.assertEqual(len({id(group["events"]) for group in rounds}), 15)
        self.assertTrue(all(ms >= 0 for ms in timing))
        rng = np.random.default_rng(seed)
        credit, quota = 0, 4
        points = list(observed[:9])
        for round_index, group in enumerate(rounds):
            self.assertEqual(group["rate"], quota / 20)
            self.assertEqual(len(group["events"]), 8)
            residuals = []
            for step, event in enumerate(group["events"]):
                i, x, y, explore, priority, residual, fallback = event
                self.assertEqual((x, y), observed[9 + 8 * round_index + step])
                credit += quota
                expected_explore = credit >= 20
                if expected_explore:
                    credit -= 20
                self.assertEqual(explore, expected_explore)
                a, ya = points[i]
                b, yb = points[i + 1]
                self.assertLess(a, x)
                self.assertLess(x, b)
                self.assertEqual(residual, abs(y - (ya + (yb - ya) * ((x-a) / (b-a)))))
                raw = weights(np.array(points), "A" if explore else "DT")
                active = [j for j in range(len(raw))
                          if np.nextafter(points[j][0], points[j+1][0]) < points[j+1][0]]
                all_zero = not any(raw[j] for j in active)
                scores = np.diff(np.array(points)[:,0]) if all_zero else raw
                self.assertEqual(i, max(active, key=lambda j: (scores[j], -j)))
                self.assertEqual((priority, fallback), (scores[i], all_zero))
                frac = rng.uniform(0.25, 0.75) if explore and code != "R1" else 0.5
                self.assertEqual(x, interior_coordinate(a, b, frac))
                if explore:
                    residuals.append(residual)
                points.insert(i+1, (x, y))
            self.assertEqual(group["meanres"], sum(residuals) / len(residuals) if residuals else None)
            self.assertEqual(group["maxres"], max(residuals, default=None))
            if code == "R3" and residuals:
                quota = min(10, quota + 1) if max(residuals) > 0.01 else max(1, quota - 1)
        base, fine = Evaluator(height, 2049), Evaluator(height, 4097)
        scores = assess(self.saved[case], rounds, code, base, fine, None)
        self.assertEqual([score["n"] for score in scores], list(range(9, 130, 8)))
        self.assertIn("fine_haus", scores[-1])
        return scores

    def test_original_line_seed(self):
        scores = self.check_trajectory("line", "R3", BASE+1)
        self.assertLessEqual(scores[-1]["max"], np.finfo(float).eps)

    def test_three_exploration_policies(self):
        for code in ("R1", "R2", "R3"):
            with self.subTest(policy=code):
                scores = self.check_trajectory("narrow", code, BASE+700)
                if code != "R3":
                    self.assertEqual(scores[-1]["explore"], 24)

    def test_baseline_and_original_assessment_guard(self):
        height, record = self.cases["narrow"], self.saved["narrow"]
        for code in ("A", "B", "R0"):
            rounds, _, old = baseline(record, code)
            scores = assess(record, rounds, code, None, None, old)
            self.assertEqual(scores[-1]["n"], 129)
            self.assertEqual(scores[-1]["hit"], old[-1]["hit"])
            self.assertEqual(scores[-1]["max"], old[-1]["max"])
        rounds[0]["events"][0][1] = record["initial"][rounds[0]["events"][0][0]][0]
        with self.assertRaises(AssertionError):
            assess(record, rounds, "R0", Evaluator(height, 17), None, None)


if __name__ == "__main__":
    unittest.main()
