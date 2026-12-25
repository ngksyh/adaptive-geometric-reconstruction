import os
from pathlib import Path
from menu import add_menu
import base64,gzip,json
root=Path(__file__).resolve().parent
raw=(Path(os.environ.get("GEOMETRY_ROOT",root.parent))/'experiments/curvature_sampling/b1/results/replay.json').read_bytes()
archive=json.loads(raw)
assert archive['format']=='02-B1-v1'
archive['extended06']=json.loads((Path(os.environ.get("GEOMETRY_ROOT",root.parent))/'experiments/curvature_sampling/b1/results/peak06-1001.json').read_text('utf8'))
raw=json.dumps(archive,ensure_ascii=False,separators=(',',':')).encode()
page=(root/'b1.template.html').read_text('utf8')
assert page.count('@@DATA@@')==1
page=add_menu(page,'02-B1')
(root/'b1.html').write_text(page.replace('@@DATA@@',base64.b64encode(gzip.compress(raw,mtime=0)).decode()),encoding='utf8')
