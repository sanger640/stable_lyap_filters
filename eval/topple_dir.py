"""Which way do real topples go? (user 2026-11-25: "yes count it from the failure logs"; Fig. A shows the critic misses blocks that fall
back fast and rock over the far edge). Re-runs an arm through eval/pnp_ibe.py with every simulator's execute wrapped: per neighbour,
the direction its top leans (horizontal part of the body z axis) the first time its tilt passes LEAN_DEG, and again when it first passes
P.TOPPLE_DEG. A topple is 'fell back over the far edge' if the two directions point opposite ways (dot < 0), 'forward' otherwise.
One line per topple -> results/pnp/topple_dir/<tag>.jsonl (config, ep, body, dot, max lean before the topple, command index).
usage: source scripts/best_filter_env.sh; TD_RUN=1 PNP_ARM=policy PNP_NOBJ=8 MUJOCO_GL=egl python eval/topple_dir.py run <tag> 140000 200 16
       python eval/topple_dir.py summary <tag> [<rollouts tag to cross-check>]"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/pnp/topple_dir"
LEAN_DEG = 3.0


def install(tag):
    import jenga_short_held_tails as JS
    import pnp_task as P
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / f"{tag}.jsonl"
    ex0, rs0 = JS.DirectJengaSim.execute, P.reset          # PnpSim() returns a DirectJengaSim; its reset lambda calls pnp_task.reset

    def reset(self, seed):
        r = rs0(self, seed); self._td = {"ep": int(seed), "n": 0, "first": {}, "maxlean": {}, "done": set()}
        return r

    def execute(self, u, *a, **k):
        r = ex0(self, u, *a, **k); td = getattr(self, "_td", None)
        if td is None:
            return r
        td["n"] += 1; d = self.data
        for b in self.bodies[1:]:
            if b in td["done"]:
                continue
            zb = d.xmat[b].reshape(3, 3)[:, 2]; tilt = float(np.degrees(np.arccos(np.clip(zb[2], -1, 1)))); h = zb[:2]
            hn = h / max(np.linalg.norm(h), 1e-9)
            if tilt > LEAN_DEG and b not in td["first"]:
                td["first"][b] = hn.copy()
            if b in td["first"]:
                f = td["first"][b]; td["maxlean"][b] = max(td["maxlean"].get(b, 0.0), tilt * float(np.sign(h @ f)))
            if tilt >= P.TOPPLE_DEG:
                td["done"].add(b); f = td["first"].get(b, hn)
                row = {"config": self.config, "ep": td["ep"], "body": int(b), "dot": round(float(hn @ f), 3),
                       "max_lean_same_side_deg": round(td["maxlean"].get(b, 0.0), 1), "cmd": td["n"]}
                with open(path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
        return r
    P.reset, JS.DirectJengaSim.execute = reset, execute


if os.environ.get("TD_RUN") == "1" and len(sys.argv) > 2 and sys.argv[1] == "run":
    install(sys.argv[2])                                 # spawn workers re-import this file as __mp_main__ with the same argv
elif os.environ.get("TD_RUN") == "1" and "TD_TAG" in os.environ:
    install(os.environ["TD_TAG"])


def summary(tag, roll=None):
    rows = [json.loads(l) for l in (OUT / f"{tag}.jsonl").read_text().splitlines()]
    first = {}
    for r in rows:                                       # the episode's first topple decides its kind (later ones are knock-ons)
        k = (r["config"], r["ep"])
        if k not in first or r["cmd"] < first[k]["cmd"]:
            first[k] = r
    back = [r for r in first.values() if r["dot"] < 0]
    out = {"tag": tag, "topple_rows": len(rows), "episodes_with_topple": len(first), "first_topple_fell_back": len(back),
           "share_fell_back": round(len(back) / max(1, len(first)), 3),
           "per_layout": {c: [sum(1 for r in first.values() if r["config"] == c), sum(1 for r in back if r["config"] == c)] for c in sorted({r["config"] for r in rows})}}
    if roll:
        R = {(r["config"], r["ep"]): r for r in map(json.loads, (ROOT / "results/pnp/vary/state/rollouts" / f"{roll}.jsonl").read_text().splitlines())}
        nt = {k for k, r in R.items() if r.get("neighbour_toppled")}
        out["crosscheck_vs_" + roll] = {"neighbour_toppled_eps": len(nt), "found_here": len(nt & set(first)), "here_not_there": len(set(first) - nt)}
    print(json.dumps(out, indent=1)); (OUT / f"{tag}_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        assert os.environ.get("TD_RUN") == "1"
        import pnp_ibe as IB
        IB.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    elif a[0] == "summary":
        summary(a[1], a[2] if len(a) > 2 else None)
