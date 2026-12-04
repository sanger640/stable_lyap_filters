import json, sys, numpy as np
from scipy.stats import binomtest
R = "results/pnp/vary/state/rollouts/"
def load(t): return {(r["config"], r["ep"]): r for r in map(json.loads, open(R + t + ".jsonl"))}
def v2(r): return bool(r["neighbour_toppled"] or r["neighbour_off_table"] or r["object_off_table"] or r["obj_tilt"] >= 45)
A, B = load(sys.argv[1]), load(sys.argv[2]); ks = sorted(set(A) & set(B))
fa = np.array([v2(A[k]) for k in ks]); fb = np.array([v2(B[k]) for k in ks]); sa = sum(A[k]["success"] for k in ks); sb = sum(B[k]["success"] for k in ks)
fix, cau = int((fa & ~fb).sum()), int((~fa & fb).sum())
print(len(ks), "fail v2", fa.sum(), "->", fb.sum(), "fixed", fix, "caused", cau, "p %.2g" % (binomtest(fix, fix + cau).pvalue if fix + cau else 1), "success", sa, "->", sb)
for c in sorted({k[0] for k in ks}):
    m = np.array([k[0] == c for k in ks]); print(" ", c, fa[m].sum(), "->", fb[m].sum(), "fixed", int((fa & ~fb & m).sum()), "caused", int((~fa & fb & m).sum()))
