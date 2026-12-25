"""Verify the saved 02-A trajectories and write a compact event stream."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import CASES

from heap_sampler import Sampler


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "results" / "replay.json"
RESULTS = HERE / "results"


def frame(sampler):
    nodes = list(sampler.points())
    return {"x": [node.x for node in nodes], "y": [node.y for node in nodes],
            "k": [node.k for node in nodes], "scores": [node.score for node in nodes[:-1]]}


def restore(records):
    """Replay measurements from JSONL; select again without calling the simulator."""
    first = next(records)
    method = first["method"]
    assert first["event"] == "initial"
    sampler = Sampler(first["points"], method, first.get("oracle_k"))
    yield frame(sampler)
    for event in records:
        assert event["event"] == "insert" and event["n"] == sampler.size + 1
        assert (event["case"], event["method"]) == (first["case"], method)
        decision = sampler.choose()
        assert event["interval"] == [decision.left.x, decision.right.x]
        assert event["score"] == decision.score and event["fallback"] == decision.fallback
        sampler.insert(decision, event["point"], event.get("oracle_k"))
        yield frame(sampler)


def trajectory(case_id, method, states):
    case = CASES[case_id]
    oracle = case.curvature if method == "E" else None
    initial = [case.probe(i / 8) for i in range(9)]
    k = [oracle(x) for x, _ in initial] if oracle else None
    sampler = Sampler(initial, method, k)
    yield {"event": "initial", "case": case_id, "method": method, "n": 9,
           "points": initial, **({"oracle_k": k} if oracle else {})}
    for before, after in zip(states, states[1:]):
        chosen = sampler.choose()
        expected = before["pick"]
        point = case.probe(chosen.midpoint)
        expected_new = (after["x"][expected + 1], after["y"][expected + 1])
        if (point != expected_new or chosen.left.x != before["x"][expected]
                or chosen.fallback != before["fallback"]):
            raise AssertionError(
                f"{case_id}/{method}/{before['n']}: selected {chosen.left.x, point}, "
                f"expected {before['x'][expected], expected_new}"
            )
        node_k = oracle(point[0]) if oracle else None
        sampler.insert(chosen, point, node_k)
        yield {"event": "insert", "case": case_id, "method": method, "n": after["n"],
               "interval": [chosen.left.x, chosen.right.x], "point": point,
               "score": chosen.score, "fallback": chosen.fallback,
               **({"oracle_k": node_k} if oracle else {})}


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def verify():
    saved = json.loads(REFERENCE.read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)
    delta_bytes = snapshot_bytes = steps = frames = 0
    with (RESULTS / "events.jsonl").open("wb") as stream:
        for case_id, case in saved.items():
            for method, states in case["runs"].items():
                events = []
                for entry in trajectory(case_id, method, states):
                    line = (compact(entry) + "\n").encode("utf-8")
                    delta_bytes += stream.write(line)
                    events.append(json.loads(line))
                for actual, expected in zip(restore(iter(events)), states, strict=True):
                    assert actual["x"] == expected["x"] and actual["y"] == expected["y"]
                    assert actual["k"] == expected["k"]
                    scores = expected["scores"]
                    if expected["fallback"]:
                        assert not any(actual["scores"])
                    else:
                        assert actual["scores"] == scores
                    snapshot_bytes += len(compact({key: expected[key] for key in actual}) + "\n")
                    frames += 1
                steps += len(events) - 1
    summary = {"trajectories": 40, "frames": frames, "matched_decisions": steps,
               "event_bytes": delta_bytes, "snapshot_geometry_bytes": snapshot_bytes,
               "original_replay_bytes": REFERENCE.stat().st_size}
    (RESULTS / "verification.json").write_text(compact(summary) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    verify()
