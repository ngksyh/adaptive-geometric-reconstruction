"""Validate the B0 heap on B1 pointwise logs and summarize paired outcomes."""
import json,sys
from statistics import median
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'b0'))
from heap_sampler import Sampler
cases=json.loads((root/'results/replay.json').read_text('utf8'))['cases']
count=0
for key,case in cases.items():
    for code,run in case['runs'].items():
        if not code.endswith('1'): continue
        engine=Sampler(case['initial'],code[:-1])
        for batch in run['events']:
            for a,b,x,y,w,priority,m,j,res,fb in batch:
                dec=engine.choose()
                assert (dec.left.x,dec.right.x,dec.midpoint,dec.fallback)==(a,b,x,fb),(key,code,x)
                engine.insert(dec,(x,y))
                count+=1
print(count,"heap choices match")
for family in ['peak','wave']:
    items=[v['runs'] for k,v in cases.items() if k.startswith(family)]
    for code in items[0]:
        z=[v[code]['scores'][-1] for v in items]
        print(family,code,*[round(median(s[k] for s in z),6) for k in ['max','fine_max','rmse','wcv','ecv']],
              'hits',sum(bool(s['hit']) for s in z),'worst',round(max(s['max'] for s in z),6))
    for metric in ['max','fine_max','rmse','wcv','ecv']:
        diff=[v['DT8']['scores'][-1][metric]-v['DT1']['scores'][-1][metric] for v in items]
        print(metric,'DT8 better/tied/worse',sum(x<0 for x in diff),diff.count(0),sum(x>0 for x in diff))
for code in cases['line']['runs']:
    print(code, *[round(median(c['runs'][code]['ms'][i] for c in cases.values()),3) for i in range(4)])
