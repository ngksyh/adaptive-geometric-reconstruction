"""Continue the two DT trajectories from 129 samples without changing the original archive."""
import csv, json
from time import perf_counter
from study import OUT, SEED, families, plan, weights, evaluate, Evaluator, np


def continue_dt(initial, prefix, batch, probe):
    events = list(prefix)
    p = sorted(initial + [e[2:4] for group in events for e in group])
    assert len(p) == 129
    while len(p) < 1001:
        group = []
        for _ in range(8 // batch):
            planned = plan(np.asarray(p), "DT", batch)
            for a,b,x,pred,w,priority,m,j,fb in planned:
                y = probe(float(x))
                group.append([a,b,x,y,w,priority,m,j,abs(y-pred),fb])
                p.append([x,y])
            p.sort()
        events.append(group)
    return events


def main():
    saved = json.loads((OUT/"replay.json").read_text("utf8"))
    case = saved["cases"]["peak06"]
    _,_,fn,target = next(f for f in families() if f[0]=="peak06")
    assert saved["seed"]==SEED and list(target)==case["target"]
    initial=case["initial"]
    center,width=target
    out={k:case[k] for k in ("truth","formula","initial","target")}
    out["runs"]={}
    rows=[]
    for batch in (1,8):
        key="DT"+str(batch)
        base=case["runs"][key]
        start=perf_counter()
        events=continue_dt(initial,base["events"],batch,lambda x:float(fn(x)))
        elapsed=perf_counter()-start
        scores=evaluate(initial,events,"DT",Evaluator(fn,2049),Evaluator(fn,4097),fn,target)
        assert scores[:16]==base["scores"]
        out["runs"][key]=dict(events=events,scores=scores,extension_seconds=elapsed)
        p=initial.copy()
        for s,group in zip(scores,[[]]+events):
            p=sorted(p+[e[2:4] for e in group])
            x,y=np.array(p).T
            i=int(np.searchsorted(x,center)-1)
            w=weights(np.asarray(p),"DT")
            rows.append(dict(method=key,n=len(p),left=x[i],right=x[i+1],nearest=min(abs(x-center)),
                rank=1+int((w>w[i]).sum()),weight=w[i],largest=w.max(),peak_error=abs(fn(center)-np.interp(center,x,y)),
                max_grid=s["max"],rmse=s["rmse"],hit=s["hit"],left_half=int(sum(x<.5))))
            if len(p) in [129,257,513,1001]:
                print(rows[-1])
        z=np.linspace(0,1,65537)
        print(key,"dense maximum",max(abs(fn(z)-np.interp(z,x,y))))
    (OUT/"peak06-1001.json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding="utf8")
    with (OUT/"peak06-1001.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
