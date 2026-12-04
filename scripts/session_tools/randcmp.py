import json, sys
sys.path.insert(0, 'eval')
from pathlib import Path
import rss_analyze as A
A.R = Path('results/pnp/rss_cluster')
pairs = [("rand", "ref"), ("rand_fric0.5", "fric0.5"), ("rand_mass2", "mass2"), ("rand_height0.8", "height0.8fix"), ("height0.8fix", "ref"), ("ref", None)]
out = {}
for st in ("fresh", "clut"):
    for a, b in pairs:
        X = A.load(f"rss_{st}_{a}"); Y = A.load(f"rss_{st}_{b}") if b else None
        s = A.summ(X, Y); s.pop("per_layout"); out[f"{st}:{a} vs {b}"] = s
        print(st, a, "vs", b, s)
json.dump(out, open(sys.argv[1], "w"), indent=1)
