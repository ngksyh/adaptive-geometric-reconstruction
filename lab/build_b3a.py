import os
"""Assemble an offline B3a viewer. Decode one compressed case on demand."""
from pathlib import Path
from menu import add_menu
import json,gzip,base64,statistics
root=Path(__file__).resolve().parent
folder=Path(os.environ.get("GEOMETRY_ROOT",root.parent))/'experiments/curvature_sampling/b3a/results'
times={}
shared=(root/'b1.template.html').read_text('utf8')
page=(root/'b3a.template.html').read_text('utf8')
payload={}
keys=['line','circle','parabola','sine','gaussian','multi','s_curve','narrow']+[f'{k}{i:02}' for k in ['peak','wave'] for i in range(20)]
keys+=['boundary_peak','alias','bumps','doppler']
import csv
with open(folder/'benchmark.csv') as f:
    bench=list(csv.reader(f))[1:]
page=page.replace('@@BENCH@@',''.join('<tr>'+''.join(f'<td>{x}</td>' for x in [a,b,round(float(c),2),d,e,h])+'</tr>' for a,b,c,d,e,f,g,h in bench))
for key in keys:
    raw=(folder/(key+'.json.gz')).read_bytes()
    d=json.loads(gzip.decompress(raw))
    assert d['key']==key and sum(map(len,d['runs'].values()))==64
    for k,runs in d['runs'].items():
        for run in runs:
            ms=run['ms']
            times.setdefault(k,[]).append([sum(ms[:3]),*ms])
    payload[key]=base64.b64encode(raw).decode()
stats={k:[statistics.median(col) if None not in col else None for col in zip(*t)] for k,t in times.items()}
page=page.replace('@@TIMES@@',json.dumps(stats))
css=shared.split('<style>')[1].split('</style>')[0].replace('@@MENUCSS@@','')
chart=shared[shared.index('function chart('):shared.index('function draw()')]
page=page.replace('@@CSS@@',css).replace('@@CHART@@',chart).replace('@@DATA@@',json.dumps(payload))
page=add_menu(page,'02-B3a')
(root/'b3a.html').write_text(page,encoding='utf8')
print(len(page),'characters')
