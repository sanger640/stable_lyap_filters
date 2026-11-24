"""Summarise the C10g RSS batch (pnp_protocol state_filter_v2 rss_batch_c10g, pos_noise_check): every arm paired with the C10g reference run on
the SAME machine (Rorqual rq_*, local GPU rssl_* vs vary_*_C10g, Nibi rss_*_c10g_*). Protection kept = (policy - arm) / (policy - reference),
policy alone = vary_{fresh,clut}_policy (no critic, device-independent).
usage: python eval/rss_c10g_analyze.py rq|rssl|nibi  -> prints a table, writes results/pnp/rss_batch_c10g_<which>.json"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rss_analyze import summ  # noqa: E402

ARMS = ["fric0.5", "fric2", "mass0.5", "mass2", "height0.8", "height1.2", "dt4", "pos1cm_nb", "pos2cm_nb", "criticonly", "always", "aggmaj",
        "aggsplit", "copies2", "copies4", "copies16"]
LOCAL = Path("results/pnp/vary/state/rollouts")
SRC = {"rq": (Path("results/pnp/rss_rorqual"), "rq_{st}_c10g", "rq_{st}_c10g_{arm}"),
       "rssl": (LOCAL, "vary_{st}_C10g", "rssl_{st}_c10g_{arm}"),
       "nibi": (Path("results/pnp/rss_cluster"), "rss_{st}_c10g", "rss_{st}_c10g_{arm}")}


def load(p):
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


if __name__ == "__main__":
    which = sys.argv[1]; d, ref_t, arm_t = SRC[which]; res = {}
    for st in ("fresh", "clut"):
        ref = load((LOCAL if which == "rssl" else d) / f"{ref_t.format(st=st)}.jsonl"); pol = load(LOCAL / f"vary_{st}_policy.jsonl")
        if ref is None:
            continue
        res[f"{st}/reference"] = s = summ(ref, None); s["policy_fail"] = summ(pol, ref)["fail"]
        print(f"{st:5} {'reference':10} n {s['n']:4} fail {s['fail']:4} succ {s['success']:4} (policy alone {s['policy_fail']})")
        for arm in ARMS:
            A = load(d / f"{arm_t.format(st=st, arm=arm)}.jsonl")
            if A is None:
                continue
            s = summ(A, ref); P = summ(pol, A)["fail"]
            s["protection_kept"] = round((P - s["fail"]) / max(P - s["ref_fail"], 1), 2); res[f"{st}/{arm}"] = s
            print(f"{st:5} {arm:10} n {s['n']:4} fail {s['fail']:4} (ref {s['ref_fail']:3}) succ {s['success']:4} (ref {s['ref_success']:4}) "
                  f"fixed {s['fixed_vs_ref']:3} caused {s['caused_vs_ref']:3} p {s['p']:.2g} kept {s['protection_kept']:5} rolls/ep {s['rolls_per_ep']:7} "
                  f"filter s/ep {s['filter_s_per_ep']:6} edits/ep {s['edited_chunks_per_ep']}")
    Path(f"results/pnp/rss_batch_c10g_{which}.json").write_text(json.dumps(res, indent=1))
