"""Final fresh-seed headline (pnp_protocol state_filter_v2 final_fresh_seeds): seeds 180000-180199, A-E and clutter, scripted policy and BC,
each alone and with C10g (Rorqual). Paired McNemar of each filter arm vs its policy alone.
usage: python eval/final_fresh_analyze.py  -> prints a table, writes results/pnp/final_fresh.json"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rss_analyze import summ  # noqa: E402

D = Path("results/pnp/final_fresh")


def load(p):
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())}


if __name__ == "__main__":
    res = {}
    for st in ("fresh", "clut"):
        for pol, fil in (("policy", "c10g"), ("bcpol", "bcc10g")):
            P, F = load(D / f"ff_{st}_{pol}.jsonl"), load(D / f"ff_{st}_{fil}.jsonl"); s = summ(F, P); s["policy_per_layout"] = summ(P)["per_layout"]
            res[f"{st}/{fil}"] = s
            print(f"{st:5} {pol:6} alone fail {s['ref_fail']:3} succ {s['ref_success']} -> +C10g fail {s['fail']:3} succ {s['success']} (n {s['n']}; fixed {s['fixed_vs_ref']}, "
                  f"caused {s['caused_vs_ref']}, p {s['p']:.2g}; rollouts/ep {s['rolls_per_ep']}, edited chunks/ep {s['edited_chunks_per_ep']})")
    Path("results/pnp/final_fresh.json").write_text(json.dumps(res, indent=1))
