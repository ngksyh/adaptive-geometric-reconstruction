"""Compare the original full scan with local updates, without truth scoring."""

import csv
import json
import platform
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np

from verify import CASES, RESULTS
from selection import select
from heap_sampler import Sampler


LIMITS = (129, 513, 2049)
REPEATS = 5


def scan(limit, probe):
    points = [probe(i / 8) for i in range(9)]
    trace = []
    while len(points) < limit:
        array = np.asarray(points)
        _, _, pick, fallback = select(array, "D")
        left, right = points[pick][0], points[pick + 1][0]
        point = probe((left + right) / 2)
        points.insert(pick + 1, point)
        trace.append((left, right, point, fallback))
    return trace


def heap(limit, probe):
    initial = [probe(i / 8) for i in range(9)]
    sampler = Sampler(initial, "D")
    trace = []
    while sampler.size < limit:
        decision = sampler.choose()
        point = probe(decision.midpoint)
        sampler.insert(decision, point)
        trace.append((decision.left.x, decision.right.x, point, decision.fallback))
    return trace


def benchmark():
    probe = CASES["multi"].probe
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for limit in LIMITS:
        expected = scan(limit, probe)
        assert heap(limit, probe) == expected
        elapsed = {"scan": [], "heap": []}
        for repeat in range(REPEATS):
            implementations = (scan, heap) if repeat % 2 == 0 else (heap, scan)
            for implementation in implementations:
                start = perf_counter_ns()
                actual = implementation(limit, probe)
                elapsed[implementation.__name__].append((perf_counter_ns() - start) / 1e6)
                assert actual == expected
                del actual
        for implementation in (scan, heap):
            tracemalloc.start()
            try:
                actual = implementation(limit, probe)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert actual == expected
            del actual
            timings = elapsed[implementation.__name__]
            rows.append({"case": "multi", "method": "D", "points": limit,
                         "implementation": implementation.__name__,
                         **{f"repeat_{i + 1}_ms": ms for i, ms in enumerate(timings)},
                         "median_ms": median(timings), "peak_traced_bytes": peak,
                         "verified_choices": len(expected)})
    with (RESULTS / "benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    environment = {"python": sys.version, "platform": platform.platform(),
                   "numpy": np.__version__, "repeats": REPEATS,
                   "warmup_runs_per_implementation_and_size": 1, "seed": None}
    (RESULTS / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["points"], row["implementation"], f'{row["median_ms"]:.3f} ms',
              f'{row["peak_traced_bytes"] / 1024:.1f} KiB')


if __name__ == "__main__":
    benchmark()
