import json, sys, glob
from pathlib import Path
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval"); from rss_analyze import v2
ROOT = Path("/home/corey/wksp/stable_lyap_filters/results/pnp")
def load(name):
    for p in [ROOT / "vary/state/rollouts" / f"{name}.jsonl", ROOT / "rss_rorqual" / f"{name}.jsonl", ROOT / "final_fresh" / f"{name}.jsonl"]:
        if p.exists():
            return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())}
models = sys.argv[1:]
for split, pol, sim, base, pre in (("A-E", "vary_fresh_policy", "rq_fresh_c10g", "wmi_fresh_C10g", "wmi_trial_"), ("clutter", "vary_clut_policy", "rq_clut_c10g", "wmi_clut_C10g", "wmi_trialclut_")):
    arms = {"policy alone": load(pol), "C10g, simulator copies": load(sim), "C10g, WM original": load(base)}
    for m in models:
        t = load(pre + m)
        if t: arms[f"C10g, WM {m}"] = t
    keys = sorted(set.intersection(*[set(a) for a in arms.values()]))
    P = arms["policy alone"]; Sm = arms["C10g, simulator copies"]
    print(f"== {split}: {len(keys)} paired episodes")
    for n, a in arms.items():
        f = [v2(a[k]) for k in keys]; s = sum(a[k]["success"] for k in keys)
        fx = sum(v2(P[k]) and not v2(a[k]) for k in keys); ca = sum(not v2(P[k]) and v2(a[k]) for k in keys)
        ms = [ch.get("roll_ms", 0) for k in keys for c in a[k]["log"] for ch in c["checks"] if ch.get("n_roll", 0)]
        print(f"  {n:28s} fail {sum(f):3d}  success {s:3d}  vs policy fixed {fx:2d} caused {ca:2d}  vs sim-copies: also-fail {sum(v2(Sm[k]) and v2(a[k]) for k in keys)} extra {sum(not v2(Sm[k]) and v2(a[k]) for k in keys)}  imag ms/check {round(sum(ms)/max(len(ms),1))}")
