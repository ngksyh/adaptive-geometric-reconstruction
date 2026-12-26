"""B3a: fixed-query exploration and offline regional diagnostics."""
import csv
import gzip
import json
from pathlib import Path
import platform
import sys
from time import perf_counter as clock

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT.parent / "b2"))
from experiment import BASE, OUT as B2, REPS, SEED, Evaluator, assess, families, weights
from geometry import interpolate_segment, leftmost_max_index, triangle_change

POLICIES = ("A", "B", "R0", "R1", "R2", "S1", "S2")
RANDOM = ("R2", "S1", "S2")
GAP = 1e-12
BUMP_CENTERS = [.10, .13, .15, .23, .25, .40, .44, .65, .76, .78, .81]
BUMP_HEIGHTS = [4, 5, 3, 4, 5, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2]
BUMP_WIDTHS = [.005, .005, .006, .01, .01, .03, .01, .01, .005, .008, .005]


def alias(x):
    x = np.asarray(x)
    return np.where(16*x == np.rint(16*x), 0., np.sin(16*np.pi*x))


def bumps(x):
    return .10 + .14 * sum(h / (1 + np.abs((x-c)/w))**4
                            for c, h, w in zip(BUMP_CENTERS, BUMP_HEIGHTS, BUMP_WIDTHS))


def cases():
    yield from families()
    yield ("boundary_peak", "0.20 + 0.50 exp(-0.5*((x-0.502)/0.005)^2)",
           lambda x: .20 + .50*np.exp(-.5*((x-.502)/.005)**2), (.502, .005))
    yield "alias", "sin(16πx), exact zero at x=k/16", alias, None
    yield "bumps", "0.10 + 0.14 Σ h/(1+abs((x-c)/w))^4 (11-term Bumps)", bumps, None
    yield ("doppler", "0.50 + 0.80 sqrt(x(1-x)) sin(2π*1.05/(x+0.05))",
           lambda x: .50 + .80*np.sqrt(x*(1-x))*np.sin(2*np.pi*1.05/(x+.05)), None)


def seed_for(index, code, rep):
    return BASE + 100*index + rep if code in RANDOM else None


def category(code, explore):
    return ("global" if code == "S1" else "directed") if explore else "regular"


def sample(probe, code, seed):
    rng = np.random.default_rng(seed)
    start = clock()
    initial = [probe(i/8) for i in range(9)]
    probe_time = clock()-start
    p = np.array(initial)
    rounds = []
    decision = update = 0.
    rejected = 0
    for r in range(15):
        events = []
        for j in range(8):
            start = clock()
            explore = code not in ("A", "B", "R0") and (8*r+j+1) % 5 == 0
            xgrid = p[:, 0]
            widths = np.diff(xgrid)
            fallback = False
            if explore and code in ("S1", "S2"):
                # Retry coordinates rejected before measurement. This consumes RNG, not queries.
                distribution = None
                if code == "S2":
                    distribution = .5 * (widths/widths.sum() + widths**2/(widths**2).sum())
                for _ in range(1024):
                    if distribution is None:
                        x = float(rng.random())
                        i = int(np.searchsorted(xgrid, x, side="right")-1)
                        priority = 1.
                    else:
                        i = int(rng.choice(len(widths), p=distribution))
                        x = float(xgrid[i] + widths[i]*rng.random())
                        priority = float(distribution[i])
                    if x-xgrid[i] >= GAP and xgrid[i+1]-x >= GAP:
                        break
                    rejected += 1
                else:
                    raise ArithmeticError("Exploration could not propose a distinct coordinate")
            else:
                method = "A" if explore else (code if code in ("A", "B") else "DT")
                w = weights(p, method)
                eligible_midpoints = xgrid[:-1] + widths*.5
                eligible = (eligible_midpoints-xgrid[:-1] >= GAP) & (xgrid[1:]-eligible_midpoints >= GAP)
                if not eligible.any():
                    raise ArithmeticError("No interval satisfies minimum spacing")
                if not eligible[leftmost_max_index(w)]:
                    rejected += 1
                fallback = not w[eligible].any()
                active = widths if fallback else w
                i = leftmost_max_index(np.where(eligible, active, -np.inf))
                priority = float(active[i])
                fraction = rng.uniform(.25, .75) if explore and code == "R2" else .5
                x = float(xgrid[i] + widths[i]*fraction)
                if x-xgrid[i] < GAP or xgrid[i+1]-x < GAP:
                    raise ArithmeticError("Directed proposal violates spacing")
            a, ya = p[i]
            b, yb = p[i+1]
            prediction = interpolate_segment(x,a,ya,b,yb)
            decision += clock()-start
            start = clock()
            _, y = probe(x)
            probe_time += clock()-start
            start = clock()
            p = np.insert(p, i+1, (x, y), axis=0)
            events.append([i, x, y, explore, priority, float(abs(y-prediction)), fallback])
            update += clock()-start
        errors = [event[5] for event in events if event[3]]
        rounds.append(dict(rate=.2 if code not in ("A", "B", "R0") else 0.,
                           events=events, meanres=sum(errors)/len(errors) if errors else None,
                           maxres=max(errors, default=None)))
    return initial, rounds, [1e3*t for t in (decision, probe_time, update)], rejected


def region(x):
    return min(int(x*8), 7)


def diagnostics(initial, rounds, code, enrich=False):
    """Replay sorted state and derive diagnostics without consulting truth."""
    points = [tuple(p) for p in initial]
    count = [0]*8
    last = [None]*8
    last_global = [None]*8
    since_global = [None]*8
    minimum = min(b[0]-a[0] for a, b in zip(points, points[1:]))
    for step, (x, _) in enumerate(points, 1):
        z = region(x)
        count[z] += 1
        last[z] = step
    states = []
    for group in [None, *rounds]:
        observations = [[] for _ in range(8)]
        if group is not None:
            for event in group["events"]:
                i, x, y, explore, priority, residual, fallback = event[:7]
                a, ya = points[i]
                b, yb = points[i+1]
                spacing = min(x-a, b-x)
                minimum = min(minimum, spacing)
                if spacing < GAP or not a < x < b:
                    raise ValueError(f"spacing {spacing:.17g} at query {len(points)+1}, x={x:.17g}")
                expected = abs(y - (ya + (yb-ya)*((x-a)/(b-a))))
                assert residual == expected
                points.insert(i+1, (x,y))
                z = region(x)
                count[z] += 1
                last[z] = len(points)
                kind = category(code, explore)
                g = triangle_change(b-a,residual)
                if kind == "global":
                    last_global[z], since_global[z] = len(points), 0.
                elif since_global[z] is not None:
                    since_global[z] += g
                observations[z].append((residual, g, explore, kind))
                if enrich:
                    event[7:] = [a, b, kind, g]
                elif len(event) > 7:
                    assert event[7:] == [a, b, kind, g]
        detail = []
        for z, entries in enumerate(observations):
            lo, hi = z/8, (z+1)/8
            gap = max(0., max(min(b[0],hi)-max(a[0],lo) for a,b in zip(points,points[1:])))
            n = len(entries)
            area = sum(e[1] for e in entries)
            detail.append(dict(observations=count[z], added=n, explores=sum(e[2] for e in entries),
                               global_checks=sum(e[3]=="global" for e in entries), max_gap=gap,
                               mean_residual=sum(e[0] for e in entries)/n if n else None,
                               max_residual=max((e[0] for e in entries),default=None), g_sum=area,
                               g_mean=area/n if n else None,
                               age=None if last[z] is None else len(points)-last[z],
                               global_age=None if last_global[z] is None else len(points)-last_global[z],
                               g_since_global=since_global[z]))
        states.append(detail)
    return states, minimum, points


def encoding(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def make_case(index, spec, results):
    key, formula, height, target = spec
    base, fine = Evaluator(height,2049), Evaluator(height,4097)
    old_file = B2 / (key+".json.gz")
    saved = json.loads(gzip.decompress(old_file.read_bytes())) if index < 48 else None
    probe = lambda x: (x,float(height(x)))
    initial = saved["initial"] if saved else [probe(i/8) for i in range(9)]
    truth = base.y.tolist()
    if saved:
        assert saved["truth"] == truth and saved["initial"] == [list(probe(i/8)) for i in range(9)]
    bundle = dict(format="02-B3a-v1", key=key, formula=formula, target=target, initial=initial,
                  truth=truth, seed=SEED, runs={})
    rows, rejected_archive = [], []
    for code in POLICIES:
        runs = bundle["runs"][code] = []
        for rep in range(REPS if code in RANDOM else 1):
            seed = seed_for(index,code,rep)
            previous = saved["runs"][code][rep] if saved and code not in ("S1","S2") else None
            rejected = 0
            if previous is not None:
                assert previous["seed"] == seed
                try:
                    diagnostics(initial, previous["rounds"], code)
                except ValueError as error:
                    rejected_archive.append(dict(case=key,policy=code,rep=rep,seed=seed,reason=str(error)))
                    previous = None
            if previous is None:
                observed, rounds, times, rejected = sample(probe,code,seed)
                assert [tuple(p) for p in initial] == observed
                source = "recomputed" if saved and code not in ("S1","S2") else "new"
            else:
                rounds, times, source = previous["rounds"], previous["ms"], "B2"
            if previous is None:
                start = clock()
                scores = assess(bundle, rounds, code,base,fine,None)
                times.append(1e3*(clock()-start))
            else:
                scores = previous["scores"]
            start = clock()
            regional, min_gap, points = diagnostics(initial,rounds,code,enrich=True)
            diagnostic_ms = 1e3*(clock()-start)
            assert len(points) == 129 and len(scores) == 16
            event_bytes = len(encoding([group["events"] for group in rounds]))
            run = dict(seed=seed,rounds=rounds,scores=scores,ms=times,origin=source,
                       regions=regional,min_gap=min_gap,rejected=rejected,
                       diagnostics_ms=diagnostic_ms,event_bytes=event_bytes)
            runs.append(run)
            rows.append(dict(case=key,policy=code,rep=rep,seed=seed,origin=source,
                             **{field:scores[-1][field] for field in
                                ("n","max","rmse","haus","fine_haus","hit","source",
                                 "scans","curves","lengths","explore","gap")},
                             min_gap=min_gap,rejected=rejected,
                             fallbacks=sum(e[6] for g in rounds for e in g["events"]),
                             decision_ms=times[0],probe_ms=times[1],update_ms=times[2],
                             audit_ms=times[3],diagnostics_ms=diagnostic_ms,event_bytes=event_bytes))
    dest = results / (key+".json.gz")
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(encoding(bundle),compresslevel=4,mtime=0))
    temp.replace(dest)
    return rows, rejected_archive


def main():
    OUT.mkdir(exist_ok=True)
    rows, failures = [], []
    for index, spec in enumerate(cases()):
        case_rows, case_failures = make_case(index,spec,OUT)
        rows.extend(case_rows)
        failures.extend(case_failures)
    with (OUT/"final.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"archive_rejections.json").write_bytes(encoding(failures))
    (OUT/"environment.json").write_bytes(encoding(dict(
        platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,case_seed=SEED,policy_seed_base=BASE,min_gap=GAP)))
    print(len(rows),"trajectories;",len(failures),"archived trajectories rejected")


if __name__ == "__main__":
    main()
