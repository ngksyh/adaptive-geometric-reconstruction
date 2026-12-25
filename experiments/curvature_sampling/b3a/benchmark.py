"""Small same-implementation CPU and memory probe, with evaluation excluded."""

import csv
import gzip
from statistics import median
import tracemalloc
from time import perf_counter

import numpy as np

from run_b3a import OUT, POLICIES, cases, diagnostics, encoding, sample, seed_for


def main():
    rows = []
    for index,spec in enumerate(cases()):
        key,_,height,_ = spec
        if key not in ("boundary_peak","bumps"):
            continue
        probe = lambda x: (x,float(height(x)))
        for code in POLICIES:
            args = (probe,code,seed_for(index,code,0))
            sample(*args)
            durations = []
            for _ in range(3):
                start = perf_counter()
                initial,rounds,costs,rejected = sample(*args)
                durations.append(1000*(perf_counter()-start))
            tracemalloc.start()
            try:
                initial,rounds,costs,rejected = sample(*args)
                retained,peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            _,_,points = diagnostics(initial,rounds,code,enrich=True)
            event_log = encoding([group["events"] for group in rounds])
            rows.append(dict(case=key,policy=code,median_sampling_ms=median(durations),
                             sampling_peak_traced_bytes=peak,sampler_return_traced_bytes=retained,
                             current_xy_payload_bytes=np.array(points).nbytes,
                             events_json_bytes=len(event_log),
                             events_gzip_bytes=len(gzip.compress(event_log,compresslevel=4,mtime=0))))
    OUT.mkdir(exist_ok=True)
    with (OUT/"benchmark.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),"performance records")


if __name__ == "__main__":
    main()
