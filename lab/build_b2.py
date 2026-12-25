import os
"""Assemble an offline B2 viewer. Decode one compressed case on demand."""
from pathlib import Path
from menu import add_menu
import json,gzip,base64,statistics
root=Path(__file__).resolve().parent
folder=Path(os.environ.get("GEOMETRY_ROOT",root.parent))/'experiments/curvature_sampling/b2/results/paired'
times={}
shared=(root/'b1.template.html').read_text('utf8')
page=(root/'b2.template.html').read_text('utf8')
payload={}
keys=['line','circle','parabola','sine','gaussian','multi','s_curve','narrow']+[f'{k}{i:02}' for k in ['peak','wave'] for i in range(20)]
for key in keys:
    raw=(folder/(key+'.json.gz')).read_bytes()
    d=json.loads(gzip.decompress(raw))
    assert d['key']==key and sum(map(len,d['runs'].values()))==86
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
page=add_menu(page,'02-B2')
(root/'b2.html').write_text(page,encoding='utf8')
print(len(page),'characters')
