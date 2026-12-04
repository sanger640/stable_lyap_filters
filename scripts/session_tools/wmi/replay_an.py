"""replay analysis: python3 replay_an.py <replay tag> <original tag>"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval"); from rss_analyze import v2
D = Path("/home/corey/wksp/stable_lyap_filters/results/pnp/vary/state/rollouts")
ld = lambda n: {(r["config"], r["ep"]): r for r in map(json.loads, (D / f"{n}.jsonl").read_text().splitlines())}
rep, org = ld(sys.argv[1]), ld(sys.argv[2])
sig = lambda r: (v2(r), r["success"], tuple(c["intervened"] for c in r["log"]))
same = [k for k in rep if k in org and sig(rep[k]) == sig(org[k])]
print(f"episodes {len(rep)}; identical outcome + edited chunks vs original: {len(same)}; differ: {sorted(set(rep) - set(same))}")
rows = []
for k, r in rep.items():
    for c in r["log"]:
        for ch in c["checks"]:
            if "sh_ms" in ch:
                rows.append((k, v2(r), c["phase"], ch))
cl = [x for x in rows if "sh_k_policy" in x[3]]
fl = [x for x in rows if "sh_k_policy_cl" in x[3]]
ed = [x for x in fl if "sh_k_out" in x[3]]
print(f"flagged checks {len(rows)}: cleared by WM at first look {len(cl)} (simulator: >=1 of 8 fail on {sum(x[3]['sh_k_policy'] > 0 for x in cl)})")
print(f"  WM said copies fail {len(fl)}: simulator agrees (>=1 fail, closed loop) on {sum(x[3]['sh_k_policy_cl'] > 0 for x in fl)}; edited {len(ed)}")
for name, sub in (("all episodes", ed), ("failed episodes", [x for x in ed if x[1]])):
    z = [x for x in sub if x[3]["wm_k_out"] == 0]
    ex = [x for x in z if x[3]["sh_k_out"] > 0]
    better = sum(x[3]["sh_k_out"] < x[3]["sh_k_policy_cl"] for x in sub); worse = sum(x[3]["sh_k_out"] > x[3]["sh_k_policy_cl"] for x in sub)
    print(f"  [{name}] edits {len(sub)}; WM 0-of-8 on applied move {len(z)}, of those simulator >=1 of 8: {len(ex)}"
          f"  | simulator count policy -> applied: lower {better}, higher {worse}, same {len(sub) - better - worse}")
    if sub:
        print("    sim policy / sim applied / WM applied counts:", [(x[3]["sh_k_policy_cl"], x[3]["sh_k_out"], x[3]["wm_k_out"]) for x in sub][:40])
ms = [x[3]["sh_ms"] for x in rows]; print("shadow ms/check median", sorted(ms)[len(ms) // 2] if ms else None)
print("  by edit size (WM 0-of-8 applied moves; simulator >=1 of 8 = exploited):")
for lo, hi in ((0, 20), (20, 40), (40, 1e9)):
    z = [x for x in ed if x[3]["wm_k_out"] == 0 and lo <= x[3]["edit_mm"] < hi]
    print(f"    edit {lo}-{hi if hi < 1e9 else 'inf'} mm: {len(z)} moves, exploited {sum(x[3]['sh_k_out'] > 0 for x in z)}, simulator mean count {sum(x[3]['sh_k_out'] for x in z) / max(len(z), 1):.1f} of 8")
