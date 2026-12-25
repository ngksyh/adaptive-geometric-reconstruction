"""Validate archived events, region diagnostics, provenance, and counts."""

from collections import Counter
import csv
import gzip
import json
from statistics import median

from run_b3a import B2, GAP, OUT, POLICIES, RANDOM, REPS, cases, diagnostics, seed_for


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def audit():
    with (OUT/"final.csv").open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 52 * 64
    recordings = iter(rows)
    origins = Counter()
    rejected = {(r["case"],r["policy"],r["rep"])
                for r in json.loads((OUT/"archive_rejections.json").read_bytes())}
    archive_bytes = 0
    alias_zero = None
    for index,(key,formula,height,target) in enumerate(cases()):
        path = OUT/(key+".json.gz")
        bundle = load(path)
        archive_bytes += path.stat().st_size
        assert bundle["format"] == "02-B3a-v1" and bundle["key"] == key
        assert bundle["formula"] == formula and tuple(bundle["runs"]) == POLICIES
        assert bundle["target"] == (list(target) if target else None)
        initial = bundle["initial"]
        assert initial == [[i/8,float(height(i/8))] for i in range(9)]
        old = load(B2/(key+".json.gz")) if index < 48 else None
        for code,runs in bundle["runs"].items():
            assert len(runs) == (REPS if code in RANDOM else 1)
            for rep,run in enumerate(runs):
                row = next(recordings)
                origin = run["origin"]
                origins[origin] += 1
                assert (row["case"],row["policy"],int(row["rep"]),row["origin"]) == (key,code,rep,origin)
                assert run["seed"] == seed_for(index, code, rep)
                assert ((key,code,rep) in rejected) == (origin == "recomputed")
                rounds = run["rounds"]
                assert len(rounds) == 15 and all(len(group["events"])==8 for group in rounds)
                events = [event for group in rounds for event in group["events"]]
                assert all(len(e)==11 and e[7]<e[1]<e[8] for e in events)
                assert [e[3] for e in events] == [
                    code not in ("A","B","R0") and j%5==0 for j in range(1,121)]
                if origin == "B2":
                    previous = old["runs"][code][rep]
                    assert run["scores"] == previous["scores"] and run["ms"] == previous["ms"]
                    assert [e[:7] for e in events] == [e for g in previous["rounds"] for e in g["events"]]
                regions, min_gap, points = diagnostics(initial,rounds,code)
                assert regions == run["regions"] and min_gap == run["min_gap"] >= GAP
                assert len(points) == 129 and len({x for x,y in points})==129
                for e in events:
                    assert e[10] == (e[8]-e[7])*e[5]/2
                expected_hit = next((j for j,(x,_) in enumerate(
                    [*initial, *((e[1],e[2]) for e in events)],1)
                                     if target and abs(x-target[0])<=target[1]),None)
                result = run["scores"][-1]
                assert expected_hit == result["hit"]
                for field in ("n","max","rmse","haus","explore"):
                    assert float(row[field]) == result[field]
                if key=="alias" and code=="A":
                    assert all(e[2]==0 for e in events[:8])
                    assert run["scores"][1]["max"] == 1
                    alias_zero = len(initial)+8
    assert next(recordings,None) is None and origins["recomputed"] == len(rejected)
    print("PASS",len(rows),"trajectories",len(rows)*120,"events",dict(origins))
    print("archive bytes",archive_bytes,"alias A exact-zero prefix",alias_zero)
    for code in POLICIES:
        group = [r for r in rows if r["policy"]==code]
        targets = [r for r in group if r["case"].startswith("peak")
                   or r["case"] in ("narrow","boundary_peak")]
        print(code,"hits",sum(bool(r["hit"]) for r in targets),"/",len(targets),
              "median max",median(float(r["max"]) for r in group),
              "boundary",sum(bool(r["hit"]) for r in targets if r["case"]=="boundary_peak"),
              "/",sum(r["case"]=="boundary_peak" for r in targets))


if __name__ == "__main__":
    audit()
