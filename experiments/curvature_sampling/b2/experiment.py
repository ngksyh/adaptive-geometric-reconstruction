"""02-B2. Incremental 8-query logs, one choice at a time. No changes to B1."""
from pathlib import Path
import csv, gzip, json, sys, platform
from time import perf_counter as clock
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'b1'))
from study import families, weights, SEED, Evaluator, OUT as B1
from geometry import interpolate_segment, leftmost_max_index
OUT=ROOT/'results'
BASE=20261226
REPS=20
TOL=.01
POLICIES=('A','B','R0','R1','R2','R3')


def choose_interval(points, scores):
    """Maximize the unchanged score over intervals that can accept a float."""
    x = points[:, 0]
    fallback = not scores.any()
    active = np.diff(x) if fallback else scores
    i = leftmost_max_index(active)
    if np.nextafter(x[i], x[i+1]) < x[i+1]:
        return i, active[i], fallback

    eligible = np.nextafter(x[:-1], x[1:]) < x[1:]
    if not eligible.any():
        raise ArithmeticError("No interval has a representable interior coordinate")
    fallback = not scores[eligible].any()
    active = np.diff(x) if fallback else scores
    i = leftmost_max_index(np.where(eligible, active, -np.inf))
    return i, active[i], fallback


def interior_coordinate(a, b, fraction):
    x = float(a + (b - a) * fraction)
    if x <= a:
        x = float(np.nextafter(a, b))
    elif x >= b:
        x = float(np.nextafter(b, a))
    if not a < x < b:
        raise ArithmeticError("No representable interior coordinate")
    return x


def run_policy(probe,code,seed,*,local=None):
    rng=np.random.default_rng(seed)
    start=clock()
    p=np.array([probe(i/8) for i in range(9)])
    measurement=clock()-start
    selection=update=0.
    rounds=[]
    quota=4 if code in ['R1','R2','R3'] else 0
    credit=0
    for _ in range(15):
        events=[]
        for _ in range(8):
            start=clock()
            credit+=quota
            explore=credit>=20
            if explore:
                credit-=20
            method='A' if explore else (local or (code if code in ('A','B') else 'DT'))
            i,priority,fallback=choose_interval(p,weights(p,method))
            u=rng.uniform(.25,.75) if explore and code in ('R2','R3') else .5
            (a,ya),(b,yb)=p[i:i+2]
            x=interior_coordinate(a,b,u)
            prediction=interpolate_segment(x,a,ya,b,yb)
            selection+=clock()-start
            start=clock()
            point=probe(x)
            measurement+=clock()-start
            start=clock()
            residual=abs(point[1]-prediction)
            p=np.insert(p,i+1,point,axis=0)
            events.append([i,x,point[1],explore,priority,residual,fallback])
            update+=clock()-start
        start=clock()
        errs=[e[5] for e in events if e[3]]
        rate=quota/20
        if code=='R3' and errs:
            quota=min(10,quota+1) if max(errs)>TOL else max(1,quota-1)
        rounds.append(dict(rate=rate,events=events,meanres=sum(errs)/len(errs) if errs else None,
                           maxres=max(errs,default=None)))
        update+=clock()-start
    return rounds,[1000*t for t in (selection,measurement,update)]


def baseline(record,code):
    prev=record['runs'][{'R0':'DT1','A':'A1','B':'B1'}[code]]
    xs=[p[0] for p in record['initial']]
    rounds=[]
    for group in prev['events']:
        events=[]
        for a,b,x,y,w,priority,m,j,res,fb in group:
            i=xs.index(a)
            assert xs[i+1]==b
            events.append([i,x,y,False,priority,res,fb])
            xs.insert(i+1,x)
        rounds.append(dict(events=events,rate=0.,meanres=None,maxres=None))
    return rounds,prev['ms'][:3],prev['scores']


def assess(record,rounds,code,base,fine,old):
    p=np.array(record['initial'])
    target=record['target']
    def inside(x):
        return target and abs(x-target[0])<=target[1]
    hit=next((i+1 for i,(x,_) in enumerate(p) if inside(x)),None)
    source='initial' if hit else None
    scans=curves=lengths=explores=0
    scores=[]
    for r,group in enumerate([None]+rounds):
        if group:
            for i,x,y,ex,priority,res,fb in group['events']:
                n=len(p)
                assert p[i,0]<x<p[i+1,0]
                scans+=n-1
                if not ex and code!='A':
                    lengths+=n-1
                    if code!='B':
                        curves+=n-2
                explores+=int(ex)
                p=np.insert(p,i+1,(x,y),axis=0)
                if not hit and inside(x):
                    hit=n+1
                    source='explore' if ex else 'local'
        if old:
            score={k:old[r][k] for k in ('max','rmse','haus')}
        else:
            score=base.score(p)
        if r==15:
            extra=fine.score(p) if not old else {k:old[r]['fine_'+k] for k in ('max','rmse','haus')}
            score.update({'fine_'+k:extra[k] for k in ('max','rmse','haus')})
        scores.append(dict(n=len(p),**score,hit=hit,source=source,scans=scans,curves=curves,lengths=lengths,
                           explore=explores,gap=max(np.diff(p[:,0]))))
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    saved=json.loads((B1/'replay.json').read_text('utf8'))
    assert saved['seed']==SEED
    rows=[]
    for idx,(key,formula,height,target) in enumerate(families()):
        record=saved['cases'][key]
        base=Evaluator(height,2049)
        fine=Evaluator(height,4097)
        assert record['truth']==base.y.tolist()
        bundle=dict(format='02-B2-v1',key=key,formula=formula,target=target,initial=record['initial'],
                    truth=record['truth'],seed=SEED,runs={})
        def probe(x):
            return x,float(height(x))
        for code in POLICIES:
            runs=bundle['runs'][code]=[]
            for rep in range(REPS if code in ('R2','R3') else 1):
                seed=BASE+100*idx+rep if code in ('R2','R3') else None
                old=None
                if code in ('A','B','R0'):
                    rounds,ms,old=baseline(record,code)
                else:
                    rounds,ms=run_policy(probe,code,seed)
                start=clock()
                scores=assess(record,rounds,code,base,fine,old)
                timing=ms+[None if old else 1000*(clock()-start)]
                runs.append(dict(seed=seed,rounds=rounds,scores=scores,ms=timing))
                rows.append(dict(case=key,policy=code,seed=seed,rep=rep,**scores[-1],
                                 decision_ms=ms[0],probe_ms=ms[1],update_ms=ms[2],audit_ms=timing[-1]))
        raw=json.dumps(bundle,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        (OUT/(key+'.json.gz')).write_bytes(gzip.compress(raw,compresslevel=4,mtime=0))
    with (OUT/'final.csv').open('w',encoding='utf8',newline='') as f:
        cols=[k for k in rows[0] if k not in ('forward','backward')]
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'environment.txt').write_text(f'{platform.platform()} Python {platform.python_version()} NumPy {np.__version__} SciPy {scipy.__version__}',encoding='utf8')
    print(len(rows),'trajectories')


if __name__=='__main__':
    main()
