"""Reproduce the B3a comparisons from archived rows, with no external packages."""
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median, quantiles

with (Path(__file__).parent / "data/b3a-final.csv").open(encoding="utf-8", newline="") as f:
    rows = list(DictReader(f))
assert len(rows) == 3328 and all(int(r["n"]) == 129 for r in rows)
groups = defaultdict(list)
for r in rows:
    groups[r["case"], r["policy"]].append(r)

def values(case, method):
    return [float(r["max"]) for r in groups[case, method]]

def errors(family, method):
    return [v for i in range(20) for v in values(f"{family}{i:02}", method)]

print("Policy  Peak hits   Peak median  Peak P95   Wave median")
for m in ("A", "B", "R0", "R1", "R2", "S1", "S2"):
    peaks = errors("peak", m)
    hits = sum(bool(r["hit"]) for r in rows if r["case"].startswith("peak") and r["policy"] == m)
    assert len(peaks) == (400 if m in ("R2", "S1", "S2") else 20)
    tail = quantiles(peaks, n=100, method="inclusive")[94]
    print(f"{m:6} {hits:3}/{len(peaks):<5}   {median(peaks):.6f}    {tail:.6f}   {median(errors('wave', m)):.6f}")

for family in ("peak", "wave"):
    pairs = list(zip(errors(family, "A"), errors(family, "R1")))
    print(f"{family} A vs R1: {sum(a<b for a,b in pairs)} wins, {sum(a==b for a,b in pairs)} ties, {sum(a>b for a,b in pairs)} losses")
found = [r["case"] for r in rows if r["case"].startswith("peak") and r["policy"] == "R0" and r["hit"]]
wins = sum(values(c, "R0")[0] < values(c, "R1")[0] for c in found)
print(f"Among peak cases found by R0, R0 beat R1 in {wins}/{len(found)}.")
