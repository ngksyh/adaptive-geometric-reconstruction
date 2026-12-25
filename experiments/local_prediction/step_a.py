"""Run the 16-case, single-step experiment with independent offline branches."""

import csv
from itertools import product
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from selection import STRATEGIES, candidate_scores, freeze_choices, observe


OUTPUT = Path(__file__).resolve().parent / "runs" / "step_a"
RESOLUTIONS = (257, 513)
FAMILIES = ("circle", "parabola", "sine", "bump")


def graph(family, phase):
    def evaluate(x):
        t = x - (0.5 + phase / 32)
        if family == "circle":
            return 0.18 + np.sqrt(0.7**2 - t**2)
        if family == "parabola":
            return 0.28 + 1.2 * t**2
        if family == "sine":
            return 0.51 + 0.16 * np.sin(4 * np.pi * t)
        return 0.37 + 0.2 * np.exp(-(t / 0.025)**2)

    return evaluate


def sign_observer(truth):
    def sign(x, y):
        return int(np.sign(y - truth(x)))

    return sign


def point_to_polyline(points, vertices):
    distance_squared = np.full(len(points), np.inf)
    for a, b in zip(vertices, vertices[1:]):
        direction = b - a
        offset = points - a
        projection = np.clip((offset @ direction) / (direction @ direction), 0, 1)
        residual = offset - projection[:, None] * direction
        distance_squared = np.minimum(distance_squared, np.sum(residual**2, axis=1))
    return float(np.sqrt(distance_squared.max()))


def reference_grid(truth, resolution):
    x = np.linspace(0, 1, 8 * (resolution - 1) + 1)
    return np.column_stack((x, truth(x)))


def distances(reference, vertices):
    x = reference[:, 0]
    model_samples = np.column_stack((x, np.interp(x, vertices[:, 0], vertices[:, 1])))
    forward = point_to_polyline(reference, vertices)
    backward = float(cKDTree(reference).query(model_samples)[0].max())
    return {"truth_to_model": forward, "model_to_truth": backward,
            "hausdorff": max(forward, backward)}


def independent_metrics(reference, vertices, augmented, candidate, resolution, global_before):
    stride = resolution - 1
    local = reference[candidate * stride:(candidate + 1) * stride + 1]
    results = {}
    for scope, before, after in (
        ("local", distances(local, vertices[candidate:candidate + 2]),
         distances(local, augmented[candidate:candidate + 3])),
        ("global", global_before, distances(reference, augmented)),
    ):
        for field in before:
            results[f"{scope}_before_{field}"] = before[field]
            results[f"{scope}_after_{field}"] = after[field]
            results[f"{scope}_gain_{field}"] = before[field] - after[field]
    return results


def rank_correlation(rows, score, metric):
    x = [row[score] for row in rows]
    y = [row[metric] for row in rows]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def evaluate_strategies(rows, choices, initial_cost):
    gain_field = "local_gain_hausdorff"
    best = max(rows, key=lambda row: (row[gain_field], -row["candidate"]))
    valid = [row for row in rows if row["disagreement"] is not None]
    best_valid = max(valid, key=lambda row: (row["disagreement"], -row["candidate"]), default=None)
    mean_gain = statistics.mean(row[gain_field] for row in rows)
    summaries = []
    for strategy in (*STRATEGIES, "turn", "turn_times_chord"):
        choice = choices.get(strategy)
        score = choice["score_used"] if choice else strategy
        if choice:
            picked = rows[choice["candidate"]]
        else:
            picked = max(rows, key=lambda row: (row[score], -row["candidate"]))
        gain = picked[gain_field]
        summaries.append({
            "case": picked["case"], "family": picked["family"], "phase": picked["phase"],
            "resolution": picked["resolution"], "strategy": strategy,
            "auxiliary": choice is None, "candidate": picked["candidate"], "score_used": score,
            "fallback": choice["fallback"] if choice else None, "local_gain": gain,
            "global_gain": picked["global_gain_hausdorff"], "best_candidate": best["candidate"],
            "best_local_gain": best[gain_field], "optimal_gap": best[gain_field] - gain,
            "online_added_queries": picked["added_queries"], "online_total_queries": initial_cost + picked["added_queries"],
            "remaining_online_budget": 289 - initial_cost - picked["added_queries"],
            "gain_per_query": gain / picked["added_queries"],
            "uniform_eight_mean_gain": mean_gain if strategy == "uniform" else None,
            "spearman_score_error": rank_correlation(rows, score, "local_before_hausdorff"),
            "spearman_score_gain": rank_correlation(rows, score, gain_field),
            "valid_disagreement_count": len(valid),
            "subset_spearman_score_error": rank_correlation(valid, strategy, "local_before_hausdorff"),
            "subset_spearman_score_gain": rank_correlation(valid, strategy, gain_field),
            "disagreement_subset_pick": best_valid["candidate"] if strategy == "disagreement" and best_valid else None,
            "disagreement_subset_gain": best_valid[gain_field] if strategy == "disagreement" and best_valid else None,
        })
    return summaries


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    details, summary, costs = [], [], []
    with (output / "events.jsonl").open("w", encoding="utf-8") as stream:
        order = 0

        def event(case, kind, **fields):
            nonlocal order
            order += 1
            stream.write(json.dumps({"order": order, "case": case, "event": kind, **fields},
                                    allow_nan=False) + "\n")

        frozen = []
        for family, phase in product(FAMILIES, range(4)):
            case = f"{family}-{phase}"
            sign = sign_observer(graph(family, phase))
            start = perf_counter()
            columns = tuple(observe(i / 8, sign) for i in range(9))
            initial_seconds = perf_counter() - start
            for index, column in enumerate(columns):
                event(case, "initial_column", column_index=index, **column.record())
            start = perf_counter()
            scores = candidate_scores(columns)
            choices = freeze_choices(scores)
            selection_seconds = perf_counter() - start
            event(case, "frozen", scores=scores, choices=choices)
            frozen.append((family, phase, case, columns, scores, choices, initial_seconds, selection_seconds))

        for family, phase, case, columns, scores, choices, initial_seconds, selection_seconds in frozen:
            truth = graph(family, phase)
            sign = sign_observer(truth)
            initial_cost = sum(len(column.queries) for column in columns)
            vertices = np.array([column.point for column in columns])
            start = perf_counter()
            references = {resolution: reference_grid(truth, resolution) for resolution in RESOLUTIONS}
            before = {resolution: distances(reference, vertices) for resolution, reference in references.items()}
            scoring_seconds = perf_counter() - start
            queries, enumeration_seconds = {}, 0.0
            per_resolution = {resolution: [] for resolution in RESOLUTIONS}
            for score in scores:
                candidate = score["candidate"]
                start = perf_counter()
                column = observe(score["midpoint"], sign)
                measure_seconds = perf_counter() - start
                enumeration_seconds += measure_seconds
                queries[candidate] = len(column.queries), measure_seconds
                branch = f"{case}/initial/{candidate}"
                event(case, "offline_branch", branch=branch, parent="initial",
                      candidate=candidate, interval=score["interval"], **column.record())
                augmented = np.insert(vertices, candidate + 1, column.point, axis=0)
                for resolution, reference in references.items():
                    start = perf_counter()
                    metrics = independent_metrics(reference, vertices, augmented, candidate, resolution,
                                                  before[resolution])
                    scoring_seconds += perf_counter() - start
                    event(case, "independent_score", branch=branch, candidate=candidate,
                          resolution=resolution, **metrics)
                    row = {"case": case, "family": family, "phase": phase, "candidate": candidate,
                           "resolution": resolution, "left_x": score["interval"][0],
                           "right_x": score["interval"][1], "midpoint": score["midpoint"],
                           "added_queries": len(column.queries),
                           **{key: score[key] for key in (*STRATEGIES, "turn", "turn_times_chord")},
                           "disagreement_valid": score["disagreement"] is not None,
                           "degeneracy": "|".join(side["reason"] for side in score["sides"] if side["reason"]),
                           **metrics}
                    details.append(row)
                    per_resolution[resolution].append(row)
            start = perf_counter()
            case_summary = [row for rows in per_resolution.values()
                            for row in evaluate_strategies(rows, choices, initial_cost)]
            scoring_seconds += perf_counter() - start
            best_changed = case_summary[0]["best_candidate"] != case_summary[len(case_summary) // 2]["best_candidate"]
            for row in case_summary:
                row["best_changes_with_resolution"] = best_changed
                row["online_added_measure_seconds_from_reused_branch"] = queries[row["candidate"]][1]
            summary.extend(case_summary)
            cost = {"case": case, "initial_queries": initial_cost,
                    "initial_seconds": initial_seconds, "all_selection_seconds": selection_seconds,
                    "offline_branches": len(queries), "offline_new_queries": sum(q for q, _ in queries.values()),
                    "offline_measure_seconds": enumeration_seconds, "scoring_seconds": scoring_seconds,
                    "cached_initial_queries_reused_per_branch": initial_cost, "failed_columns": 0}
            costs.append(cost)
            event(case, "accounting", **{key: value for key, value in cost.items() if key != "case"})

    write_csv(output / "candidates.csv", details)
    write_csv(output / "strategies.csv", summary)
    write_csv(output / "costs.csv", costs)
    environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                   "numpy": np.__version__, "scipy": scipy.__version__, "seed": None,
                   "resolutions_per_initial_interval": RESOLUTIONS}
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(OUTPUT)
