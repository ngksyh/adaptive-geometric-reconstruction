import math, time, csv, tracemalloc
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle

N, LIMIT, TOL = 8, 5000, .001
clock = time.perf_counter

def corners(x,y,h):
    return [(x,y),(x+h,y),(x+h,y+h),(x,y+h)]

def crossings(c, data):
    pts = corners(*c)
    hits = []
    for a,b in zip(pts,pts[1:]+pts[:1]):
        a,b = sorted((a,b))
        u,v = data[a],data[b]
        if (u<0)!=(v<0):
            hits.append(tuple(i+(j-i)*u/(u-v) for i,j in zip(a,b)))
    return hits

def cover(points):
    p = list(points)
    events = []
    for i,a in enumerate(p):
        for j in range(i):
            s = math.dist(a,p[j])/(points[a]+points[p[j]])
            if s<1:
                events.append((s,i,j))
    roots = list(range(len(p)))
    def root(i):
        while i!=roots[i]:
            roots[i]=roots[roots[i]]
            i=roots[i]
        return i
    count=len(p)
    for _,i,j in sorted(events):
        a,b=root(i),root(j)
        if a!=b:
            roots[a]=b
            count-=1
    return count,[(p[i],p[j]) for _,i,j in events]

def run(query,local,limit=LIMIT):
    start=clock()
    cells=[(i/N,j/N,1/N) for i in range(N) for j in range(N)]
    data,history={},[]
    prev=None
    for k in range(10):
        t=clock()
        fresh=sorted({p for c in cells for p in corners(*c)}-data.keys())
        selection=clock()-t
        t=clock()
        for p in fresh:
            data[p]=query(*p)
        measured=clock()-t
        t=clock()
        h=cells[0][2]
        active={c:hits for c in cells if (hits:=crossings(c,data))}
        balls={p:.73*h for hits in active.values() for p in hits}
        interp=clock()-t
        t=clock()
        components,edges=cover(balls)
        topology=clock()-t
        t=clock()
        edge_set={frozenset(e) for e in edges}
        segments=[(a,b) for hits in active.values() for a,b in zip(hits[::2],hits[1::2])
                  if frozenset((a,b)) in edge_set]
        interp+=clock()-t
        t=clock()
        # Compare new edge midpoint measurements with old linear predictions.
        residual=None
        if k:
            residual=max((abs(data[m]-(data[a]+data[b])/2)
                for c in old_active for pts in [corners(*c)]
                for a,b in zip(pts,pts[1:]+pts[:1])
                for m in [tuple((i+j)/2 for i,j in zip(a,b))]),default=0.)
        reason=''
        if local and not active:
            reason='no crossing'
        elif components and components==prev and residual is not None:
            if residual<=TOL:
                reason='tolerance'
            elif last is not None and residual>=.98*last:
                reason='low gain'
        prev,last=components,residual
        criteria=clock()-t
        t=clock()
        # Refine cells supporting a model segment or an ambiguous crossing.
        targets=[c for c,hits in active.items() if len(hits)!=2 or
                 frozenset(hits) in edge_set] if local else cells
        children=[]
        if not reason:
            children=[(a,b,h/2) for x,y,_ in targets for a,b in corners(x,y,h/2)]
            if len(data)+len({p for c in children for p in corners(*c)}-data.keys())>limit:
                reason='budget'
            elif k==9:
                reason='depth'
        selection+=clock()-t
        row=dict(level=k,h=h,r=.73*h,new=len(fresh),queries=len(data),cells=len(cells),
                 active=len(active),centers=len(balls),edges=len(edges),components=components,
                 residual=residual,stop=reason,select_ms=selection*1000,query_ms=measured*1000,
                 interp_ms=interp*1000,topology_ms=topology*1000,criteria_ms=criteria*1000,
                 cumulative_ms=(clock()-start)*1000)
        history.append((row,fresh,balls,edges,segments,active))
        if reason:
            return history
        old_active,cells=active,children

cases={'circle':[(.41,.51,.263)],'hidden':[(.41,.51,.263),(.8125,.8125,.041)],
       'near':[(.31,.51,.181),(.69,.51,.181)]}

def oracle(disks):
    return lambda x,y:min(math.hypot(x-a,y-b)-r for a,b,r in disks)

def evaluate(disks,segments):
    angle=np.arange(4096)*2*np.pi/4096
    truth=np.vstack([np.c_[a+r*np.cos(angle),b+r*np.sin(angle)] for a,b,r in disks])
    if not segments:
        return math.inf,0
    model=np.vstack([np.linspace(a,b,65) for a,b in segments])
    error=max(cKDTree(a).query(b)[0].max() for a,b in [(model,truth),(truth,model)])
    # Count closed polygon components only for regular degree-two graphs.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    degree=Counter(p for e in segments for p in e)
    ids={p:i for i,p in enumerate(degree)}
    i,j=zip(*[(ids[a],ids[b]) for a,b in segments])
    graph=csr_matrix((np.ones(len(i)),(i,j)),shape=(len(ids),)*2)
    return error,connected_components(graph,directed=False,return_labels=False) if set(degree.values())=={2} else None

def plot(name,disks,A,U):
    fig,axes=plt.subplots(2,3,figsize=(11,7.6),layout='constrained')
    for ax,(row,new,balls,edges,lines,active),title in zip(axes.flat,[A[0]]*3+[A[1],A[-1],U[-1]],
        ['1   Global scan','2   Open balls + adjacency','3   Coarse interpolation','4   Local measurements','5   Adaptive','6   Uniform']):
        n=int(title[0])
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xticks=[],yticks=[])
        ax.set_title(title,loc='left',weight='bold')
        if n in (1,4):
            for x,y,h in A[0][-1]:
                ax.add_patch(plt.Rectangle((x,y),h,h,color='#fce5bd'))
            ax.scatter(*zip(*A[0][1]),s=10,color='#34465a')
            if n==4:
                ax.scatter(*zip(*new),s=10,color='#de572e')
                ax.add_collection(LineCollection(A[0][4],colors='gray',linestyles='dotted'))
        if n==2:
            ax.add_collection(PatchCollection([Circle(p,r) for p,r in balls.items()],color='teal',alpha=.16))
            ax.add_collection(LineCollection(edges,colors='#558794',linewidths=.7))
        if n in (2,3):
            ax.scatter(*zip(*balls),s=12,color='#de572e',zorder=4)
        if n>=3:
            ax.add_collection(LineCollection(lines,colors='#007c79',linewidths=2.5))
        if n>=5:
            for a,b,r in disks:
                ax.add_patch(Circle((a,b),r,fill=False,color='#af3161',ls='--',lw=1.3))
        ax.set_xlabel(f"Q={row['queries']}   h=1/{round(1/row['h'])}   "+(row['stop'] or f"balls={len(balls)}"))
    fig.suptitle(name+'    |    amber: selected cells     orange: crossings (2–3) / new probes (4)     dashed red: reference (5–6)')
    fig.savefig(name+'.png',dpi=145)
    plt.close(fig)

if __name__=='__main__':
    rows=[]
    for name,disks in cases.items():
        runs=[]
        for mode in ['adaptive','uniform']:
            args=oracle(disks),mode=='adaptive'
            history=run(*args)
            runs.append(history)
            tracemalloc.start()
            repeat=run(*args)
            peak=tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            for (row,_,_,_,lines,_),other in zip(history,repeat):
                assert lines==other[4]
                err,loops=evaluate(disks,lines)
                rows.append(dict(case=name,mode=mode,**row,peak_KiB=peak/1024,error=err,loops=loops))
                print(name,mode,row['queries'],row['components'],loops,round(err,6),row['stop'],round(row['cumulative_ms'],2),round(peak/1024))
        plot(name,disks,*runs)
    with open('results.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

