import os
"""Bundle the saved 02-A replay into a single offline document."""
from pathlib import Path
from menu import add_menu
import base64
import gzip
import json
import math

root = Path(__file__).resolve().parent
source = Path(os.environ.get("GEOMETRY_ROOT",root.parent)) / "experiments/curvature_sampling/results/replay.json"
data = json.loads(source.read_text(encoding="utf-8"))
assert set(data) == set("line circle parabola sine gaussian multi s_curve narrow".split())
for name, obj in data.items():
    assert len(obj["truth"]) >= 2 and set(obj["runs"]) == set("ABCDE")
    for key, states in obj["runs"].items():
        assert len(states) == 121
        for n, s in enumerate(states, 9):
            assert s["n"] == len(s["x"]) == len(s["y"]) == len(s["k"]) == n
            assert len(s["scores"]) == n-1
            assert s["oracle_queries"] == (n if key == "E" else 0)
            assert all(math.isfinite(s[m]) for m in ("ms","max","rmse","haus","forward","backward"))
            assert s["haus"] == max(s["forward"],s["backward"])
            x,y,k = s["x"],s["y"],s["k"]
            assert x[0]==0 and x[-1]==1 and all(a<b for a,b in zip(x,x[1:]))
            if n==129:
                assert s["pick"] is None
                continue
            i = s["pick"]
            assert i == s["scores"].index(max(s["scores"]))
            after = states[n-8]
            assert after["x"] == x[:i+1]+[(x[i]+x[i+1])/2]+x[i+1:]
            assert y == after["y"][:i+1]+after["y"][i+2:]
            assert max(s["scores"]) == s["scores"][i]
blob = json.dumps(data, separators=(",",":"), ensure_ascii=False, allow_nan=False).encode()
template = (root / "template.html").read_text(encoding="utf-8")
template=add_menu(template,'02-A')
out = root / "index.html"
out.write_text(template.replace("@@DATA@@",base64.b64encode(gzip.compress(blob,mtime=0)).decode()),encoding="utf-8")
print("Verified 8 x 5 x 121 frames.",out.stat().st_size,"bytes")
