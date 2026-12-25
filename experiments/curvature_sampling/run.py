"""Generate 02-A checkpoints, observation events and the panel replay."""

import csv
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree

from cases import CASES
from selection import METHODS, select


OUTPUT = Path(__file__).resolve().parent / "results"
CHECKPOINTS = (9, 17, 33, 65, 100, 129)
METRICS = ("max", "rmse", "haus", "forward", "backward")
GRID_SIZE = 2049


class Evaluator:
    def __init__(self, height, resolution):
        self.x = np.linspace(0, 1, resolution)
        self.y = height(self.x)
        self.points = np.column_stack((self.x, self.y))
        self.tree = cKDTree(self.points)

    def score(self, points):
        model_y = np.interp(self.x, points[:, 0], points[:, 1])
        error = model_y - self.y
        # Include every knot, even if adaptive refinement goes below grid width.
        model_x = np.union1d(self.x, points[:, 0])
        model = np.column_stack((model_x, np.interp(model_x, points[:, 0], points[:, 1])))
        forward = float(cKDTree(model).query(self.points)[0].max())
        backward = float(self.tree.query(model)[0].max())
        return {"max": float(np.abs(error).max()), "rmse": float(np.sqrt(np.mean(error**2))),
                "haus": max(forward, backward), "forward": forward, "backward": backward}


def sample(method, probe, oracle, evaluator, fine_evaluator, event):
    """Observe one new point per transition, with separate algorithm/evaluation clocks."""
    if (method == "E") != (oracle is not None):
        raise ValueError("Exactly method E may call the curvature oracle")
    observations, oracle_k = [], []
    query_ms = oracle_ms = select_ms = evaluation_ms = 0.0
    measured_x = set()
    states = []

    def measure(x, insert_at, parent_pick):
        nonlocal query_ms, oracle_ms
        if x in measured_x:
            raise ValueError(f"Repeated x={x}")
        start = perf_counter()
        point = probe(x)
        query_ms += (perf_counter() - start) * 1000
        if x != point[0] or not np.isfinite(point).all():
            raise ValueError(f"Invalid probe result: {point}")
        measured_x.add(x)
        observations.insert(insert_at, point)
        k = None
        if oracle is not None:
            start = perf_counter()
            k = oracle(x)
            oracle_ms += (perf_counter() - start) * 1000
            oracle_k.insert(insert_at, k)
        event("probe", query=len(observations), x=x, y=point[1],
              parent_pick=parent_pick, oracle_k=k)

    for i in range(9):
        measure(i / 8, i, None)

    previous = None
    while True:
        n = len(observations)
        start = perf_counter()
        points = np.asarray(observations)
        k, scores, pick, fallback = select(points, method, oracle_k if oracle else None)
        select_ms += (perf_counter() - start) * 1000
        start = perf_counter()
        metrics = evaluator.score(points)
        fine = fine_evaluator.score(points) if n in CHECKPOINTS else {}
        evaluation_ms += (perf_counter() - start) * 1000
        gain = {key: previous[key] - metrics[key] if previous else None for key in METRICS}
        state = {
            "n": n, "x": points[:, 0].tolist(), "y": points[:, 1].tolist(), "k": k.tolist(),
            "scores": scores.tolist(), "pick": pick if n < 129 else None, "fallback": fallback,
            **metrics, "ms": query_ms + oracle_ms + select_ms,
            "query_ms": query_ms, "oracle_ms": oracle_ms, "selection_ms": select_ms,
            "evaluation_ms": evaluation_ms, "oracle_queries": len(oracle_k),
            "gain": gain,
        }
        if fine:
            state["fine"] = fine
        states.append(state)
        event("state", **{key: value for key, value in state.items() if key not in ("x", "y", "k", "scores")})
        if n == 129:
            return states
        previous = metrics
        midpoint = (points[pick, 0] + points[pick + 1, 0]) / 2
        measure(float(midpoint), pick + 1, pick)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    replay, checkpoints = {}, []
    with (output / "events.jsonl").open("w", encoding="utf-8") as log:
        order = 0

        def event(kind, **fields):
            nonlocal order
            order += 1
            log.write(json.dumps({"order": order, "case": case_id, "method": method,
                                  "event": kind, **fields}, allow_nan=False) + "\n")

        for case_id, case in CASES.items():
            evaluator = Evaluator(case.y, GRID_SIZE)
            fine_evaluator = Evaluator(case.y, 2 * GRID_SIZE - 1)
            replay[case_id] = {"formula": case.formula, "truth": evaluator.y.tolist(), "runs": {}}
            for method in METHODS:
                states = sample(method, case.probe, case.curvature if method == "E" else None,
                                evaluator, fine_evaluator, event)
                replay[case_id]["runs"][method] = states
                fallbacks = sum(state["fallback"] for state in states[:-1])
                for n in CHECKPOINTS:
                    state = states[n - 9]
                    keys = (*METRICS, "ms", "query_ms", "oracle_ms", "selection_ms",
                            "evaluation_ms", "oracle_queries", "pick", "fallback")
                    checkpoints.append({
                        "case": case_id, "method": method, "oracle": method == "E", "n": n,
                        **{key: state[key] for key in keys},
                        **{f"gain_{key}": state["gain"][key] for key in METRICS},
                        **{f"fine_{key}": state["fine"][key] for key in METRICS},
                        "fallback_selections_complete_run": fallbacks,
                    })
    with (output / "replay.json").open("w", encoding="utf-8") as stream:
        json.dump(replay, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with (output / "checkpoints.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=checkpoints[0])
        writer.writeheader()
        writer.writerows(checkpoints)
    environment = {"python": sys.version, "platform": platform.platform(),
                   "numpy": np.__version__, "scipy": scipy.__version__,
                   "evaluation_grid": GRID_SIZE, "checkpoint_grid": 2 * GRID_SIZE - 1,
                   "random_seed": None}
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(OUTPUT)
