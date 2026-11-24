"""Adapter observability test with wrist force (user 2026-11-24: "yea do the cheap test"; pnp_protocol state_filter_v2 adapter_obs_force).
Same truth worlds, candidates, episodes and 0.5 s windows as eval/adapter_obs.py; adds the net external force on the hand (hand + both
fingers: the sum of contact forces from everything else, i.e. what a wrist force sensor or the Franka's external-force estimate reports).
  replay      each window is replayed from the stored start state in the truth world and in each of the 9 candidates (deterministic); per
              window it keeps the objects' end positions and the hand force averaged over each of the 5 commands (5 x 3, newtons)
  evidence    observed = truth replay + noise: positions N(0, pnp_task.PERC_SIGMA) per axis (as before); force N(0, s) per axis per command
              mean, s = 0.1 N (a wrist force/torque sensor) or 1.0 N (the Franka's built-in estimate; its slow bias is not modelled)
  score       running Gaussian log-likelihood since the episode start, positions only / force only / both; identified = the best candidate
              at the end of each phase is the truth; chance 1/9
The objects weigh 50 g (0.49 N), so mass x0.5 vs nominal differs by 0.25 N while held.
usage: python eval/adapter_obs_force.py run [procs]  -> results/pnp/adapter_obs_force.npz;  python eval/adapter_obs_force.py summary"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_obs import CANDS, LAYOUTS, SEEDS, TRUTHS, WIN, perturb, positions  # noqa: E402

OUT = Path("results/pnp/adapter_obs_force.npz")
HAND = ("hand", "left_finger", "right_finger")
NOISE_F = (0.1, 1.0)


class _ForceMj:
    """stands in for the mujoco module inside one PnpSim: after every mj_step adds the net contact force on the hand to `acc`"""

    def __init__(self, mj, model, hand):
        self._mj, self._model, self._hand, self.acc, self.n = mj, model, hand, np.zeros(3), 0

    def __getattr__(self, k):
        return getattr(self._mj, k)

    def mj_step(self, m, d):
        self._mj.mj_step(m, d)
        f6 = np.zeros(6); tot = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            h1, h2 = b1 in self._hand, b2 in self._hand
            if h1 == h2:
                continue
            self._mj.mj_contactForce(m, d, i, f6); fw = c.frame.reshape(3, 3).T @ f6[:3]
            tot += fw if h2 else -fw
        self.acc += tot; self.n += 1


def _make(config, fric, mass):
    import pnp_task as P
    s = P.PnpSim(config); s.renderer.close(); s.segment_renderer.close(); perturb(s, fric, mass)
    s.mj = _ForceMj(s.mj, s.model, {s.model.body(n).id for n in HAND}); return s


def _replay(s, start, cmds):
    import pnp_task as P
    P.restore(s, start); F = []
    for a in cmds:
        s.mj.acc[:] = 0; s.mj.n = 0; s.execute(a); F.append(s.mj.acc / max(s.mj.n, 1))
    return positions(s), np.array(F)


def job(args):
    import pnp_task as P
    import uncertainty_monitor_dev as um
    config, seed, (tf, tm) = args
    sim = P.PnpSim(config); sim.renderer.close(); sim.segment_renderer.close(); perturb(sim, tf, tm)
    tru = _make(config, tf, tm); scr = {c: _make(config, *c) for c in CANDS}
    sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)])
    steps = []
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); phase = ex.phase; nz = snippets[rng.integers(len(snippets))]
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; steps.append((P.snapshot(sim), a, phase)); sim.execute(a)
        if ex.phase == "done":
            break
    steps.append((P.snapshot(sim), None, "end"))
    W = []
    for i in range(0, len(steps) - WIN, WIN):
        cmds = [steps[i + k][1] for k in range(WIN)]
        tp, tF = _replay(tru, steps[i][0], cmds); P.restore(sim, steps[i + WIN][0]); drift = float(np.abs(positions(sim) - tp).max())
        cp, cF = zip(*(_replay(scr[c], steps[i][0], cmds) for c in CANDS))
        W.append({"t": round(0.1 * i, 1), "phase": steps[i][2], "tp": tp, "tF": tF, "cp": np.array(cp), "cF": np.array(cF), "drift": drift})
    for s in [sim, tru, *scr.values()]:
        s.close()
    return {"config": config, "seed": int(seed), "truth": (tf, tm), "windows": W}


def run(procs=4):
    import multiprocessing as mp
    jobs = [(c, s, t) for t in TRUTHS for c in LAYOUTS for s in SEEDS]; eps = []
    with mp.get_context("spawn").Pool(procs) as pool:
        for ep in pool.imap_unordered(job, jobs):
            eps.append(ep); print(ep["config"], ep["seed"], ep["truth"], len(ep["windows"]), "windows; replay drift max (m)",
                                  max(w["drift"] for w in ep["windows"]), flush=True)
    np.savez_compressed(OUT, eps=np.array(eps, dtype=object))


def summary():
    import collections
    import pnp_task as P
    eps = list(np.load(OUT, allow_pickle=True)["eps"]); order = ["approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done"]
    methods = {"positions": (1, None)} | {f"force {s} N": (0, s) for s in NOISE_F} | {f"both, force {s} N": (1, s) for s in NOISE_F}
    res = {}
    for name, (use_p, sF) in methods.items():
        res[name] = {}
        for t in TRUTHS:
            acc = collections.defaultdict(list)
            for ep in eps:
                if tuple(ep["truth"]) != t:
                    continue
                rng = np.random.default_rng([11, ep["seed"], LAYOUTS.index(ep["config"]), int(t[0] * 10), int(t[1] * 10)])
                S = np.zeros(len(CANDS)); last = {}
                for w in sorted(ep["windows"], key=lambda w: w["t"]):
                    op = w["tp"] + rng.normal(0, P.PERC_SIGMA, w["tp"].shape); z = rng.normal(0, 1, w["tF"].shape)
                    if use_p:
                        S += ((w["cp"] - op[None]) ** 2).sum((1, 2)) / P.PERC_SIGMA ** 2
                    if sF:
                        S += ((w["cF"] - (w["tF"] + sF * z)[None]) ** 2).sum((1, 2)) / sF ** 2
                    b = CANDS[int(np.argmin(S))]; last[w["phase"]] = (b == t, b[0] == t[0], b[1] == t[1])
                for ph, v in last.items():
                    acc[ph].append(v)
            res[name][f"fric{t[0]}_mass{t[1]}"] = {ph: {"identified": round(float(np.mean([a[0] for a in acc[ph]])), 2),
                                                        "friction_ok": round(float(np.mean([a[1] for a in acc[ph]])), 2),
                                                        "mass_ok": round(float(np.mean([a[2] for a in acc[ph]])), 2), "episodes": len(acc[ph])}
                                                   for ph in order if ph in acc}
            print(f"{name:20s} truth friction x{t[0]} mass x{t[1]}:", {ph: v["identified"] for ph, v in res[name][f"fric{t[0]}_mass{t[1]}"].items()})
    held = [np.linalg.norm(w["tF"], axis=1).mean() for ep in eps for w in ep["windows"] if w["phase"] in ("lift", "carry") and tuple(ep["truth"]) == (1.0, 1.0)]
    res["hand_force_N_nominal_lift_carry_median"] = round(float(np.median(held)), 3) if held else None
    res["replay_drift_max_m"] = float(max(w["drift"] for ep in eps for w in ep["windows"]))
    Path("results/pnp/adapter_obs_force.json").write_text(json.dumps(res, indent=1)); print("hand force while carrying (nominal), median N:", res["hand_force_N_nominal_lift_carry_median"], "replay drift", res["replay_drift_max_m"])


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 4), "summary": summary}[sys.argv[1]]()
