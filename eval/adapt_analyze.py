"""Adapter in the loop (pnp_protocol state_filter_v2 adapter_loop): the real world is off-nominal (friction x0.5 or mass x2), the filter is not told.
Arms per truth and set: policy alone, nominal imagination, oracle (imagination = truth), adapter point estimate, adapter posterior.
Gap recovered = (nominal - arm) / (nominal - oracle), failures (v2). Nominal truth: point / posterior vs the Rorqual C10g reference (cost when nothing is wrong).
usage: python eval/adapt_analyze.py  -> prints a table, writes results/pnp/adapt_loop.json"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rss_analyze import summ  # noqa: E402

D = Path("results/pnp/adapt_rorqual"); REF = Path("results/pnp/rss_rorqual")


def load(p):
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


if __name__ == "__main__":
    res = {}
    for st in ("fresh", "clut"):
        for t in ("fric0.5", "mass2"):
            A = {a: load(D / f"ad_{st}_{t}_{a}.jsonl") for a in ("policy", "nominal", "oracle", "point", "posterior")}
            nom = A["nominal"]
            if nom is None:
                continue
            fn, fo = summ(nom, A["oracle"])["fail"], summ(A["oracle"], nom)["fail"]
            for a, R in A.items():
                if R is None:
                    continue
                s = summ(R, nom); f = s["fail"]; fo_ = summ(A["oracle"], R)["fail"]; fn_ = s["ref_fail"]
                s["gap_recovered"] = round((fn_ - f) / (fn_ - fo_), 2) if fn_ != fo_ else None; res[f"{st}/{t}/{a}"] = s
                print(f"{st:5} truth {t:7} {a:9} n {s['n']:4} fail {f:4} (nominal {fn_:3}, oracle {fo_:3}) succ {s['success']:4} vs nominal: fixed {s['fixed_vs_ref']:3} "
                      f"caused {s['caused_vs_ref']:3} p {s['p']:.2g}  gap recovered {s['gap_recovered']}  rolls/ep {s['rolls_per_ep']}")
        ref = load(REF / f"rq_{st}_c10g.jsonl")
        for a in ("point", "posterior"):
            R = load(D / f"ad_{st}_nom_{a}.jsonl")
            if R is None or ref is None:
                continue
            s = summ(R, ref); res[f"{st}/nominal/{a}"] = s
            print(f"{st:5} truth nominal {a:9} n {s['n']:4} fail {s['fail']:4} (C10g ref {s['ref_fail']:3}) succ {s['success']:4} (ref {s['ref_success']}) "
                  f"fixed {s['fixed_vs_ref']} caused {s['caused_vs_ref']} p {s['p']:.2g}")
    Path("results/pnp/adapt_loop.json").write_text(json.dumps(res, indent=1))
