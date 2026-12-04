import json,sys
from scipy.stats import binomtest
R="results/pnp/vary/state/rollouts/"
def L(t): return {(r["config"],r["ep"]):r for r in map(json.loads,open(R+t+".jsonl"))}
for st in ("fresh","clut"):
    ref=L(f"vary_{st}_C10g"); pol=L(f"vary_{st}_policy")
    print(st,"policy",sum(r["fail"] for r in pol.values()),"/",len(pol),"C10g",sum(r["fail"] for r in ref.values()),"/",len(ref))
    for t in (f"vary_{st}_C10s0",f"vary_{st}_C10m",f"wmi_{st}_C10g"):
        x=L(t); k=set(x)&set(ref); f=sum(x[i]["fail"] for i in k)
        b=sum(x[i]["fail"] and not ref[i]["fail"] for i in k); c=sum(ref[i]["fail"] and not x[i]["fail"] for i in k)
        p=binomtest(b,b+c).pvalue if b+c else 1
        fx=sum(pol[i]["fail"] and not x[i]["fail"] for i in k if i in pol); cs=sum(x[i]["fail"] and not pol[i]["fail"] for i in k if i in pol)
        ed=sum(x[i]["chunks_intervened"] for i in k)/len(k)
        kinds={kk:sum(x[i].get(kk,False) for i in k) for kk in ("neighbour_toppled","neighbour_off_table","object_off_table")}
        print(f"  {t}: fail {f}/{len(k)}  vs C10g worse {b} better {c} p={p:.3g}  vs policy fixed {fx} caused {cs}  edits/ep {ed:.2f} {kinds}")
    for t in (f"vary_{st}_C10g",):
        x=ref; print("  C10g kinds",{kk:sum(r.get(kk,False) for r in x.values()) for kk in ("neighbour_toppled","neighbour_off_table","object_off_table")}, "edits/ep",sum(r["chunks_intervened"] for r in x.values())/len(x))
