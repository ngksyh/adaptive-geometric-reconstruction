"""B2 paired ablations. Extend archived records without replacing the originals."""
from experiment import (OUT,BASE,REPS,Evaluator,assess,run_policy,families,
                        gzip,json,csv,clock,np)

def main():
    dest=OUT/'paired'
    dest.mkdir(exist_ok=True)
    rows=[]
    for idx,(key,_,height,_) in enumerate(families()):
        data=json.loads(gzip.decompress((OUT/(key+'.json.gz')).read_bytes()))
        output=dest/(key+'.json.gz')
        if output.exists():
            archive=json.loads(gzip.decompress(output.read_bytes()))
            assert archive['key']==key and archive['truth']==data['truth']
            for code in ('A1','A2','B1','B2'):
                runs=archive['runs'][code]
                assert len(runs)==(1 if code.endswith('1') else REPS)
                for rep,run in enumerate(runs):
                    assert len(run['rounds'])==15 and run['scores'][-1]['n']==129
                    assert run['seed']==(BASE+100*idx+rep if code.endswith('2') else None)
                    ms=run['ms']
                    rows.append(dict(case=key,policy=code,rep=rep,seed=run['seed'],**run['scores'][-1],
                                     decision_ms=ms[0],probe_ms=ms[1],update_ms=ms[2],audit_ms=ms[3]))
            continue
        base,fine=Evaluator(height,2049),Evaluator(height,4097)
        assert base.y.tolist()==data['truth']
        def probe(x):
            return x,float(height(x))
        for code in ('A1','A2','B1','B2'):
            local,kind=code
            runs=data['runs'][code]=[]
            for rep in range(1 if kind=='1' else REPS):
                seed=BASE+100*idx+rep if kind=='2' else None
                rounds,ms=run_policy(probe,'R'+kind,seed,local=local)
                start=clock()
                scores=assess(data,rounds,local,base,fine,None)
                ms.append((clock()-start)*1000)
                if code=='A1':
                    old=data['runs']['A'][0]
                    for r,q in zip(rounds,old['rounds']):
                        assert [e[:3] for e in r['events']]==[e[:3] for e in q['events']]
                runs.append(dict(seed=seed,rounds=rounds,scores=scores,ms=ms))
                rows.append(dict(case=key,policy=code,rep=rep,seed=seed,**scores[-1],
                                 decision_ms=ms[0],probe_ms=ms[1],update_ms=ms[2],audit_ms=ms[3]))
        raw=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        temp=output.with_suffix('.tmp')
        temp.write_bytes(gzip.compress(raw,compresslevel=4,mtime=0))
        temp.replace(output)
    with (dest/'additional.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows),'supplementary trajectories')

if __name__=='__main__':
    main()
