"""Read-only exact comparisons against a small set of historical trajectories."""

import gzip
import json

import numpy as np

from b3a import run_b3a as b3a
import study as b1
import experiment as b2
from cases import CASES
from selection import select


def read_case(folder, key):
    return json.loads(gzip.decompress((folder / (key + ".json.gz")).read_bytes()))


def check_02a():
    replay = json.loads((b3a.ROOT.parent / "results/replay.json").read_text("utf8"))
    for key in ("line", "narrow", "multi"):
        for mode, states in replay[key]["runs"].items():
            for state in states:
                points = np.column_stack((state["x"], state["y"]))
                oracle = [CASES[key].curvature(x) for x in state["x"]] if mode == "E" else None
                k, scores, pick, fallback = select(points, mode, oracle)
                assert k.tolist() == state["k"], (key, mode, state["n"], "curvature")
                assert scores.tolist() == state["scores"], (key, mode, state["n"], "score")
                assert fallback == state["fallback"], (key, mode, state["n"], "fallback")
                if state["n"] < 129:
                    assert pick == state["pick"], (key, mode, state["n"], "pick")
                    following = states[state["n"]-8]
                    x = (state["x"][pick] + state["x"][pick+1]) / 2
                    assert CASES[key].probe(x) == (following["x"][pick+1], following["y"][pick+1])
    return 15


def check_b1_b2():
    archive = json.loads((b1.OUT / "replay.json").read_text("utf8"))["cases"]
    cases = {key: height for key, _, height, _ in b1.families()}
    for key in ("line", "narrow", "peak06", "wave03"):
        height = cases[key]
        probe = lambda x: (x, float(height(x)))
        for method in ("A", "B", "DT"):
            for batch in (1, 8):
                initial, rounds, _ = b1.sample(probe, method, batch)
                assert list(map(list, initial)) == archive[key]["initial"], key
                assert rounds == archive[key]["runs"][method+str(batch)]["events"], (key, method, batch)
        previous = read_case(b2.OUT, key)
        for method in ("R1", "R2", "R3"):
            old = previous["runs"][method][1 if method != "R1" else 0]
            rounds, _ = b2.run_policy(probe, method, old["seed"])
            assert rounds == old["rounds"], (key, method)
    return 24, 12


def check_b3a():
    specs = list(b3a.cases())
    count = 0
    for index, (key, _, height, _) in enumerate(specs):
        if key not in ("line", "narrow", "peak06", "wave03", "alias"):
            continue
        archive = read_case(b3a.OUT, key)
        trials = [(method, rep) for method in ("S1", "S2") for rep in (0, 1)]
        if key == "line":
            trials.append(("R2", 3))
        if key == "alias":
            trials.append(("R1", 0))
        for method, rep in trials:
            old = archive["runs"][method][rep]
            seed = b3a.seed_for(index, method, rep)
            assert seed == old["seed"], (key, method, rep)
            initial, rounds, _, rejected = b3a.sample(lambda x: (x, float(height(x))), method, seed)
            regions, gap, _ = b3a.diagnostics(initial, rounds, method, enrich=True)
            assert list(map(list, initial)) == archive["initial"], (key, method, rep)
            assert (rounds, regions, gap, rejected) == (
                old["rounds"], old["regions"], old["min_gap"], old["rejected"]
            ), (key, method, rep)
            count += 1
    return count


if __name__ == "__main__":
    a = check_02a()
    b, c = check_b1_b2()
    d = check_b3a()
    print(f"Exact archive match: 02-A {a}, B1 {b}, B2 {c}, B3a {d} trajectories")
    print(f"Compared {120*(a+b+c+d)} insertions without writing experiment output")
