import json,sys,collections
from scipy.stats import binomtest
def load(f):
    d={}
    for l in open(f):
        r=json.loads(l); r["fail"]=bool(r["neighbour_toppled"] or r["neighbour_off_table"] or r["object_off_table"] or r["obj_tilt"]>=45); d[(r["ep"],r["config"])]=r
    return d
def stats(d):
    n=len(d); f=sum(r["fail"] for r in d.values()); s=sum(r["success"] for r in d.values())
    ch=lost=fl=ed=0
    for r in d.values():
        for c in r["log"]:
            for k in c.get("checks",[]):
                ch+=1; lost+=k.get("lost",False) or k["vnow"]<0; fl+=k["vnow"]>=0 and False; ed+=k.get("edited",False)
    per=collections.Counter(r["config"] for r in d.values() if r["fail"])
    return n,f,s,lost/ch,ed/ch,dict(sorted(per.items()))
def paired(a,b):
    k=set(a)&set(b); x=sum(a[i]["fail"] and not b[i]["fail"] for i in k); y=sum(b[i]["fail"] and not a[i]["fail"] for i in k)
    return x,y,binomtest(x,x+y).pvalue if x+y else 1
for set_ in ["fresh","clut"]:
    print("==",set_)
    R={}
    for t in ["C10b","C30b","C100b","C30b_nosl","C100b_nosl"]:
        R[t]=load(f"vary_{set_}_{t}.jsonl"); n,f,s,lo,ed,per=stats(R[t])
        print(f"{t:12s} n={n} fail={f} succ={s} lost%={100*lo:.1f} edited%checks={100*ed:.1f} {per}")
    for N in ["C30b","C100b"]:
        print(N,"skip vs noskip (skip-only fails, noskip-only fails, p):",paired(R[N],R[N+"_nosl"]))
        print(N,"nosl vs C10b:",paired(R[N+"_nosl"],R["C10b"]))
