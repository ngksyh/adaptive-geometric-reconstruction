"""02-B1. Run from the project root with python -B. No changes to 02-A."""
from pathlib import Path
from time import perf_counter as clock
import csv, json, sys, platform
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cases import CASES, gaussian
from geometry import chord_lengths, interpolate_segment, leftmost_max_index, menger
from run import Evaluator

SEED = 20261225
METHODS = ("A", "B", "C", "DT", "F")
POWERS = {"C":1, "DT":0.5, "F":2}
OUT = HERE / "results"


def families():
    for name, c in CASES.items():
        yield name, c.formula, c.y, (0.6875, 0.008) if name=="narrow" else None
    rng = np.random.default_rng(SEED)
    for j in range(20):
        center, width = rng.uniform(.56, .94), rng.uniform(.004, .025)
        peak = gaussian(.5,center,width)[0]
        broad = gaussian(.24,.24,.11)[0]
        yield f"peak{j:02}", f"0.2 + 0.24 exp(-((x-0.24)/0.11)^2) + 0.5 exp(-((x-{center})/{width})^2)", lambda x,p=peak,b=broad:.2+b(x)+p(x), (center,width)
    for j in range(20):
        freq, phase = int(rng.integers(5,16)),rng.uniform(0,2*np.pi)
        yield f"wave{j:02}", f"0.5 + 0.22 sin(4πx+0.4) + 0.035 sin({2*freq}πx+{phase})", lambda x,f=freq,p=phase:.5+.22*np.sin(4*np.pi*x+.4)+.035*np.sin(2*np.pi*f*x+p), None


def weights(p, method):
    v = np.diff(p,axis=0)
    if method=="A":
        return v[:,0]
    length = chord_lengths(v)
    if method=="B":
        return length
    density = menger(p)**POWERS[method]
    return length * ((density[1:]+density[:-1])/2)


def plan(p, method, size):
    """Freeze the old segments. Allocate capacity first, then equally space each segment's inserts."""
    w = weights(p,method)
    fallback = not np.any(w)
    active = np.diff(p[:,0]) if fallback else w
    parts = np.ones(len(w),dtype=int)
    allocations = []
    for _ in range(size):
        i = leftmost_max_index(active/parts)
        allocations.append((i,int(parts[i]),float(active[i]/parts[i])))
        parts[i] += 1
    result = []
    for i,j,priority in allocations:
        (a,ya),(b,yb) = p[i:i+2]
        x = a+(b-a)*(j/int(parts[i]))
        if not a<x<b:
            raise ArithmeticError("unrepresentable interval")
        pred = interpolate_segment(x,a,ya,b,yb)
        result.append((a,b,x,pred,w[i],priority,int(parts[i]),j,fallback))
    return result


def sample(probe, method, batch):
    start=clock()
    initial=[probe(j/8) for j in range(9)]
    points=np.array(initial)
    query=clock()-start
    decision=update=0.
    rounds=[]
    for _ in range(15):
        events=[]
        for _ in range(8//batch):
            start=clock()
            planned=plan(points,method,batch)
            decision+=clock()-start
            new=[]
            for a,b,x,pred,w,priority,m,j,fb in planned:
                start=clock()
                point=probe(float(x))
                query+=clock()-start
                new.append(point)
                events.append([a,b,x,point[1],w,priority,m,j,abs(point[1]-pred),fb])
            start=clock()
            points=np.vstack((points,new))
            points=points[points[:,0].argsort()]
            update+=clock()-start
        rounds.append(events)
    return initial,rounds,[1e3*t for t in (decision,query,update)]


def cv(values):
    mean=float(np.mean(values))
    return float(np.std(values)/mean) if mean>0 else None


def evaluate(initial,rounds,method,evaluator,fine,height,target):
    p=np.array(initial)
    records=[]
    hit=next((i+1 for i,(x,y) in enumerate(initial) if target and abs(x-target[0])<=target[1]),None)
    for r,ev in enumerate([[]]+rounds):
        if ev:
            if target and hit is None:
                hit=next((len(p)+j+1 for j,e in enumerate(ev) if abs(e[2]-target[0])<=target[1]),None)
            p=np.vstack((p,[e[2:4] for e in ev]))
            p=p[p[:,0].argsort()]
        assert len(p)==9+8*r and np.all(np.diff(p[:,0])>0)
        score=evaluator.score(p)
        w=weights(p,method)
        # Separate validation at the same 33 fractional positions on each segment.
        t=np.linspace(0,1,33)
        x,y=p.T
        z=x[:-1,None]+np.diff(x)[:,None]*t
        err=np.abs(height(z)-(y[:-1,None]+np.diff(y)[:,None]*t)).max(axis=1)
        res=[e[8] for e in ev]
        score.update(n=len(p),wcv=cv(w),ecv=cv(err) if err.max()>1e-14 else None,
                     total=float(w.sum()),maxgap=float(np.diff(x).max()),
                     maxres=max(res,default=None),meanres=float(np.mean(res)) if ev else None,hit=hit)
        if r==15:
            score.update({"fine_"+k:v for k,v in fine.score(p).items()})
        records.append(score)
    return records


def run():
    OUT.mkdir(exist_ok=True)
    data={"format":"02-B1-v1","seed":SEED,"cases":{}}
    rows=[]
    for key,formula,height,target in families():
        base=Evaluator(height,2049)
        fine=Evaluator(height,4097)
        item={"formula":formula,"truth":base.y.tolist(),"target":target,"runs":{}}
        data["cases"][key]=item
        def probe(x):
            return x,float(height(x))
        for method in METHODS:
            for batch in (1,8):
                initial,events,ms=sample(probe,method,batch)
                start=clock()
                records=evaluate(initial,events,method,base,fine,height,target)
                ms.append((clock()-start)*1000)
                item["initial"]=initial
                item["runs"][method+str(batch)]={"events":events,"scores":records,"ms":ms}
                for score in records:
                    rows.append(dict(case=key,method=method,batch=batch,**score))
    (OUT/"replay.json").write_text(json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False),encoding="utf-8")
    with (OUT/"scores.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"environment.txt").write_text(f"{platform.platform()}\nPython {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}\n",encoding="utf-8")
    print(len(rows),"checkpoints")


if __name__=="__main__":
    run()
