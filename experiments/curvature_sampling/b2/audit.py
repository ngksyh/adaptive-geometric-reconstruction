"""Check saved B2 schemas, accounting and event replay without new probes."""

import csv
import gzip
import json
import sys

import numpy as np

from experiment import B1, BASE, OUT, POLICIES, REPS, SEED, TOL, baseline, families


FINAL = (
    "case", "policy", "seed", "rep", "n", "max", "rmse", "haus",
    "fine_max", "fine_rmse", "fine_haus", "hit", "source", "scans",
    "curves", "lengths", "explore", "gap", "decision_ms", "probe_ms",
    "update_ms", "audit_ms",
)


def audit():
    saved = json.loads((B1 / "replay.json").read_text("utf8"))
    assert saved["seed"] == SEED
    summary = []
    with (OUT / "final.csv").open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream)
        assert tuple(rows.fieldnames) == FINAL
        for index, (key, formula, _, target) in enumerate(families()):
            record = saved["cases"][key]
            with gzip.open(OUT / (key + ".json.gz"), "rt", encoding="utf8") as archive:
                bundle = json.load(archive)
            assert tuple(bundle) == ("format", "key", "formula", "target", "initial", "truth", "seed", "runs")
            assert bundle["format"] == "02-B2-v1"
            assert (bundle["key"], bundle["formula"], bundle["target"], bundle["seed"]) == (
                key, formula, list(target) if target else None, SEED)
            assert bundle["initial"] == record["initial"] and bundle["truth"] == record["truth"]
            assert tuple(bundle["runs"]) == POLICIES
            for code, replicas in bundle["runs"].items():
                assert len(replicas) == (REPS if code in ("R2", "R3") else 1)
                for rep, run in enumerate(replicas):
                    data = audit_run(index, record, target, code, rep, run)
                    row = next(rows)
                    assert row == {field: "" if value is None else str(value)
                                   for field, value in dict(case=key, **data).items()
                                   if field in FINAL}
                    summary.append((target, code, data["hit"], data["explore"], data["max"]))
        assert next(rows, None) is None
    assert len(summary) == 48 * 44
    print(f"PASS: 48 archives, {len(summary)} trajectories and {len(summary)*120} insertion events")
    for code in POLICIES:
        targets = [row for row in summary if row[0] and row[1] == code]
        print(code, f"target hits {sum(row[2] is not None for row in targets)}/{len(targets)}",
              "median final max", float(np.median([row[4] for row in summary if row[1] == code])))
    for code in ("R1", "R2", "R3"):
        counts = [row[3] for row in summary if row[1] == code]
        print(code, "exploratory samples min/median/max", min(counts), float(np.median(counts)), max(counts))


def audit_run(index, record, target, code, rep, run):
    assert tuple(run) == ("seed", "rounds", "scores", "ms")
    assert len(run["rounds"]) == 15 and len(run["scores"]) == 16
    seed = BASE + 100 * index + rep if code in ("R2", "R3") else None
    assert run["seed"] == seed
    archived = code in ("A", "B", "R0")
    if archived:
        groups, ms, old = baseline(record, code)
        assert run["rounds"] == groups and run["ms"] == ms + [None]
    else:
        assert all(ms >= 0 for ms in run["ms"])
    points = [tuple(p) for p in record["initial"]]

    def inside(x):
        return target is not None and abs(x - target[0]) <= target[1]

    hit = next((i for i, (x, _) in enumerate(points, 1) if inside(x)), None)
    source = "initial" if hit is not None else None
    scans = lengths = curves = explores = credit = 0
    quota = 0 if archived else 4
    score = run["scores"][0]
    assert (score["n"], score["hit"], score["source"]) == (9, hit, source)
    for group, score in zip(run["rounds"], run["scores"][1:], strict=True):
        group_fields = ("events", "rate", "meanres", "maxres") if archived else (
            "rate", "events", "meanres", "maxres")
        assert tuple(group) == group_fields
        assert group["rate"] == quota / 20 and len(group["events"]) == 8
        errors = []
        for i, x, y, explore, priority, residual, fallback in group["events"]:
            credit += quota
            assert explore == (credit >= 20)
            if explore:
                credit -= 20
                errors.append(residual)
            n = len(points)
            assert 0 <= i < n - 1 and points[i][0] < x < points[i+1][0]
            assert np.isfinite([x, y, priority, residual]).all() and residual >= 0
            assert isinstance(fallback, bool)
            points.insert(i+1, (x, y))
            if hit is None and inside(x):
                hit, source = n+1, "explore" if explore else "local"
            explores += explore
            scans += n - 1
            if not explore and code != "A":
                lengths += n - 1
                if code != "B":
                    curves += n - 2
        assert group["meanres"] == (sum(errors) / len(errors) if errors else None)
        assert group["maxres"] == max(errors, default=None)
        if code == "R3" and errors:
            quota = min(10, quota+1) if max(errors) > TOL else max(1, quota-1)
        assert (score["n"], score["hit"], score["source"]) == (len(points), hit, source)
        assert (score["scans"], score["curves"], score["lengths"], score["explore"]) == (
            scans, curves, lengths, explores)
        assert score["gap"] == max(b[0] - a[0] for a, b in zip(points, points[1:]))
    assert len(points) == 129
    if archived:
        for i, stage in enumerate(run["scores"]):
            for field in ("max", "rmse", "haus"):
                assert stage[field] == old[i][field]
                if i == 15:
                    assert stage["fine_"+field] == old[i]["fine_"+field]
    decision, probe, update, assessment = run["ms"]
    return dict(policy=code, seed=seed, rep=rep, **score, decision_ms=decision,
                probe_ms=probe, update_ms=update, audit_ms=assessment)


if __name__ == "__main__":
    audit()
