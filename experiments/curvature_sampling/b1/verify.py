"""Check saved trajectories independently of the allocator and compare old A/B/C."""
import json
from bisect import insort
from study import HERE, OUT, families, np, METHODS

d=json.loads((OUT/'replay.json').read_text('utf8'))['cases']
old=json.loads((HERE.parent/'results'/'replay.json').read_text('utf8'))
assert len(d)==48
count=0
for key,_,fn,target in families():
    case=d[key]
    assert set(case['runs'])=={m+str(b) for m in METHODS for b in (1,8)}
    for code,run in case['runs'].items():
        p=case['initial'].copy()
        assert [x for x,y in p]==[i/8 for i in range(9)]
        assert len(run['events'])==15 and len(run['scores'])==16
        batch=int(code[-1])
        for r in range(16):
            x,y=np.array(p).T
            assert len(p)==len(set(x))==9+8*r
            assert np.allclose(y,fn(x),atol=1e-14,rtol=0)
            diff=np.interp(np.linspace(0,1,2049),x,y)-case['truth']
            s=run['scores'][r]
            assert abs(max(abs(diff))-s['max'])<1e-13
            assert abs(np.sqrt(np.mean(diff**2))-s['rmse'])<1e-13
            if key in old and code in ['A1','B1','C1']:
                assert list(x)==old[key]['runs'][code[0]][8*r]['x']
            if r==15: break
            events=run['events'][r]
            assert len(events)==8
            for off in range(0,8,batch):
                v=np.array(p)
                dx,dy=np.diff(v,axis=0).T
                h=np.hypot(dx,dy)
                k=2*abs(dx[:-1]*dy[1:]-dx[1:]*dy[:-1])/(h[:-1]*h[1:]*np.hypot(dx[:-1]+dx[1:],dy[:-1]+dy[1:]))
                k=np.pad(k,1,mode='edge')
                m=code[:-1]
                q=k**{'A':0,'B':0,'C':1,'DT':.5,'F':2}[m]
                w=dx if m=='A' else h*(q[:-1]+q[1:])/2
                active=w if w.any() else dx
                parts=np.ones(len(w))
                group=events[off:off+batch]
                for a,b,t,z,raw,priority,n,j,res,fb in group:
                    i=list(v[:,0]).index(a)
                    assert b==v[i+1,0] and a<t<b and j==parts[i]
                    assert np.isclose(w[i],raw,rtol=1e-9,atol=1e-14) and fb==(not w.any())
                    assert np.isclose(priority,max(active/parts),rtol=1e-9,atol=1e-14)
                    assert abs(res-abs(z-np.interp(t,*v.T)))<1e-12
                    parts[i]+=1
                for a,b,t,z,raw,priority,n,j,res,fb in group:
                    assert n==parts[list(v[:,0]).index(a)] and abs(t-a-(b-a)*j/n)<1e-14
                    insort(p,[t,z])
                    count+=1
print("Verified",count,"inserts, 7680 checkpoint errors and 24 baseline trajectories at checkpoints")
