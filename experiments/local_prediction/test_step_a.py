import csv
import json
from pathlib import Path
import unittest

import numpy as np

from selection import Column, candidate_scores, distance_to_bracket, fit_side, freeze_choices, observe
from step_a import distances, graph, independent_metrics, rank_correlation, reference_grid, sign_observer


OUTPUT = Path(__file__).resolve().parent / "runs" / "step_a"


class Formulas(unittest.TestCase):
    def test_column_budget_and_exact_zero(self):
        column = observe(0.25, lambda x, y: (y > 0.399) - (y < 0.399))
        self.assertEqual(len(column.queries), 17)
        self.assertLess(column.bracket[0], 0.399)
        self.assertGreater(column.bracket[1], 0.399)
        self.assertEqual(column.bracket[1] - column.bracket[0], 1 / 2048)
        coarse_hit = observe(0.25, lambda x, y: (y > 0.5) - (y < 0.5))
        self.assertEqual(coarse_hit.point, (0.25, 0.5))
        self.assertEqual(len(coarse_hit.queries), 5)
        bisect_hit = observe(0.25, lambda x, y: (y > 0.4375) - (y < 0.4375))
        self.assertEqual(len(bisect_hit.queries), 10)
        self.assertEqual(bisect_hit.point[1], 0.4375)
        with self.assertRaises(ValueError):
            observe(0.25, lambda x, y: 1)

    def test_circle_parabola_and_invalid_projection(self):
        a, b, neighbor = (0, 0), (1, 0), (-1, 1)
        result = fit_side(a, b, neighbor)
        circle_mid = 1.5 - np.sqrt(2.5)
        self.assertAlmostEqual(result["curvature"], 1 / np.sqrt(2.5))
        self.assertAlmostEqual(result["normal_differences"][1], abs(circle_mid + 0.125))
        mirror = fit_side(a, b, (-1, -1))
        self.assertEqual(result["disagreement"], mirror["disagreement"])
        self.assertEqual(fit_side(a, b, (-1, 0))["disagreement"], 0)
        invalid = fit_side(a, b, (0, 1))
        self.assertEqual(invalid["reason"], "coincident_projection")
        self.assertIsNone(invalid["disagreement"])
        self.assertGreater(invalid["curvature"], 0)
        self.assertEqual(fit_side(a, b, (2, 2))["reason"], "third_point_on_other_branch")

    def test_history_and_fallback_ties(self):
        columns = tuple(Column(i / 8, (y, y), ()) for i, y in
                        enumerate((0.5, 0.625, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)))
        scores = candidate_scores(columns)
        self.assertEqual(scores[0]["history"], 0.125 / 4)
        self.assertEqual(scores[1]["history"], scores[0]["history"])
        self.assertEqual(distance_to_bracket(0.5, (0.49, 0.51)), 0)
        scores[0]["disagreement"] = None
        choice = freeze_choices(scores)
        self.assertEqual(choice["history"]["candidate"], 0)
        self.assertEqual(choice["disagreement"]["candidate"], choice["longest"]["candidate"])
        self.assertEqual(choice["disagreement"]["score_used"], "longest")
        self.assertIsNone(rank_correlation([{"a": 1, "b": i} for i in range(3)], "a", "b"))

    def test_directional_score_and_signed_gain(self):
        reference = reference_grid(lambda x: np.zeros_like(x), 9)
        vertices = np.array([(i / 8, 0) for i in range(9)])
        augmented = np.insert(vertices, 1, (1 / 16, 0.125), axis=0)
        result = independent_metrics(reference, vertices, augmented, 0, 9, distances(reference, vertices))
        for scope in ("local", "global"):
            self.assertEqual(result[f"{scope}_before_hausdorff"], 0)
            self.assertEqual(result[f"{scope}_gain_hausdorff"], -0.125)
            self.assertEqual(result[f"{scope}_after_model_to_truth"], 0.125)
            self.assertGreater(result[f"{scope}_after_truth_to_model"], 0)


class Replay(unittest.TestCase):
    def test_saved_event_chain_and_costs(self):
        for name in ("events.jsonl", "candidates.csv"):
            if not (OUTPUT / name).is_file():
                self.skipTest(f"01 archive not generated: {OUTPUT / name}")
        with (OUTPUT / "events.jsonl").open(encoding="utf-8") as stream:
            events = [json.loads(line) for line in stream]
        with (OUTPUT / "candidates.csv").open(encoding="utf-8", newline="") as stream:
            rows = {(row["case"], int(row["candidate"]), int(row["resolution"])): row
                    for row in csv.DictReader(stream)}
        self.assertEqual(list(range(1, len(events) + 1)), [event["order"] for event in events])
        initial, frozen, branches, scores, accounted = {}, {}, {}, set(), set()
        for event in events:
            case, kind = event["case"], event["event"]
            family, phase = case.split("-")
            if kind in ("initial_column", "offline_branch"):
                column = observe(event["x"], sign_observer(graph(family, int(phase))))
                self.assertEqual(json.loads(json.dumps(column.record())),
                                 {key: event[key] for key in column.record()})
                self.assertLessEqual(event["cost"], 17)
                self.assertEqual(len({(q["x"], q["y"]) for q in event["queries"]}), event["cost"])
            if kind == "initial_column":
                self.assertNotIn(case, frozen)
                columns = initial.setdefault(case, [])
                self.assertEqual(event["column_index"], len(columns))
                columns.append(column)
            elif kind == "frozen":
                self.assertNotIn(case, frozen)
                self.assertEqual(len(initial[case]), 9)
                computed = candidate_scores(initial[case])
                self.assertEqual(json.loads(json.dumps(computed)), event["scores"])
                self.assertEqual(freeze_choices(computed), event["choices"])
                frozen[case] = event
            elif kind == "offline_branch":
                self.assertEqual(len(frozen), 16)
                self.assertEqual(event["parent"], "initial")
                candidate = frozen[case]["scores"][event["candidate"]]
                self.assertEqual(event["x"], candidate["midpoint"])
                self.assertEqual(event["interval"], candidate["interval"])
                self.assertNotIn(event["branch"], branches)
                initial_cost = sum(len(col.queries) for col in initial[case])
                self.assertLessEqual(initial_cost + event["cost"], 170)
                branches[event["branch"]] = event
            elif kind == "independent_score":
                branch = branches[event["branch"]]
                key = (case, branch["candidate"], event["resolution"])
                self.assertNotIn(key, scores)
                self.assertEqual(int(rows[key]["added_queries"]), branch["cost"])
                for field in ("local", "global"):
                    for metric in ("truth_to_model", "model_to_truth", "hausdorff"):
                        name = f"{field}_gain_{metric}"
                        self.assertEqual(event[name], float(rows[key][name]))
                        self.assertEqual(event[name], event[f"{field}_before_{metric}"] -
                                         event[f"{field}_after_{metric}"])
                scores.add(key)
            elif kind == "accounting":
                costs = [branch["cost"] for branch in branches.values() if branch["case"] == case]
                self.assertEqual(len(costs), 8)
                self.assertEqual(sum(costs), event["offline_new_queries"])
                self.assertLessEqual(event["initial_queries"] + sum(costs), 289)
                self.assertNotIn(case, accounted)
                accounted.add(case)
            else:
                self.fail(f"Unexpected event {kind}")
        self.assertEqual(len(accounted), 16)
        self.assertEqual(len(branches), 128)
        self.assertEqual(len(scores), 256)
        self.assertEqual(scores, set(rows))


if __name__ == "__main__":
    unittest.main()
