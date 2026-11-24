"""RSS evaluation arms (user 2026-11-22: imperfect imagination, baselines, compute vs safety; run on the Alliance cluster).
Wraps pnp_ibe at runtime (pnp_ibe is not edited). With no RSS_* variable set it is the headline filter exactly (same draws).

Imperfect imagination: the real world is unchanged; only the imagined copies (the 8 scratch simulators) get the error.
  RSS_IMAG_FRIC=k     sliding friction of every geom x k in the copies
  RSS_IMAG_MASS=k     mass and inertia of the picked object and the neighbours x k
  RSS_IMAG_HEIGHT=k   height of the picked object and the neighbours x k (footprint unchanged, so flush neighbours do not overlap);
                      each body is raised / lowered so its bottom stays where it was (upright approximation: dz = dh * |R_zz|)
  RSS_IMAG_POS=s      per copy, each object's xy shifted by N(0, s) metres; a draw is rejected (up to 10 tries, then the shallowest kept)
                      if it makes any object penetrate anything by more than 1 mm
  RSS_IMAG_POS_NB=1   with RSS_IMAG_POS: shift the neighbours only, not the picked object (check of the 1-2 cm arms: shifting the object the
                      fingers are closing on predicts a collision at almost every grasp check)
  RSS_IMAG_DT=k       physics timestep x k in the copies (substeps per 0.1 s command / k): a cheaper, coarser simulator
Baselines:
  RSS_CRITIC_ONLY=1   the critic's check + Adam edit, no imagination (pnp_sjf2.Filter2 with the same settings)
  RSS_ALWAYS=1        imagination at every check: the critic's gate (Q > 0.9 V) is skipped, everything else unchanged
  RSS_FALLBACK=1      Sim2CBF-style shield (arXiv 2611.22954): no critic; at every check the copies run each candidate's 2 commands, then a
                      retract fallback for 1 s, then hold 1 s; candidates blend the policy's commands toward the retract (beta 1, .75, .5, .25, 0);
                      the largest beta with no copy failing is applied (beta 0 = retract), worst case over copies as in Sim2CBF
  RSS_AGG=any|majority|split   which imagined counts trigger an edit at the first check: any (>= 1 of 8, default), majority (>= 4 of 8),
                      split (1-7 of 8: irreversible fragility only; all 8 failing passes as "intended")
Compute:
  RSS_COPIES=n        imagined copies per judgement (default 8)
Every check also logs n_roll (copy rollouts simulated for it) and roll_ms.
  RSS_DEVICE=cpu      run the critic on the CPU (cluster CPU nodes); the recorded-GPU-call speedup is skipped (same maths); the tag does not change
usage: <the usual pnp_ibe env> + RSS_* python eval/pnp_rss.py run <tag> <seed0> <n> [procs]"""
import inspect
import os
from pathlib import Path
import sys
import time
import textwrap

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_ibe as I  # noqa: E402

P, W, J, V2 = I.P, I.W, I.J, I.V2
ENV = {k: v for k, v in os.environ.items() if k.startswith("RSS_") and k != "RSS_DEVICE"}
DEV = os.environ.get("RSS_DEVICE", "cuda")
if DEV == "cpu":
    import torch
    torch.cuda.make_graphed_callables = lambda f, sample, **k: f
FRIC, MASS, HEIGHT = (float(os.environ.get(k, 1)) for k in ("RSS_IMAG_FRIC", "RSS_IMAG_MASS", "RSS_IMAG_HEIGHT"))
POS, DTK = float(os.environ.get("RSS_IMAG_POS", 0)), int(os.environ.get("RSS_IMAG_DT", 1))
POS_NB = "RSS_IMAG_POS_NB" in os.environ                # position noise on the neighbours only (the picked object is where the hand / policy has it)
AGG = os.environ.get("RSS_AGG", "any")
ALWAYS, CRITIC_ONLY, FALLBACK = ("RSS_ALWAYS" in os.environ, "RSS_CRITIC_ONLY" in os.environ, "RSS_FALLBACK" in os.environ)
MISMATCH = FRIC != 1 or MASS != 1 or HEIGHT != 1 or POS > 0 or DTK != 1
if "RSS_COPIES" in os.environ:
    I.COPIES = int(os.environ["RSS_COPIES"])
STEP_MAX = 0.02                                          # retract speed: 2 cm per 0.1 s command (= JF_MAX_STEP)
BETAS = (1.0, 0.75, 0.5, 0.25, 0.0)
I.V2.TAG = I.V2.TAG + ("_rss" + "".join(f"{k[4:].lower()}{v}" for k, v in sorted(ENV.items())) if ENV else ""); I.J.TAG = I.V2.TAG


def _perturb_model(s):
    """apply the static mismatch (friction, mass, height, timestep) to a scratch simulator once"""
    if getattr(s, "_rss_done", False):
        return s
    m = s.model
    if FRIC != 1:
        m.geom_friction[:, 0] *= FRIC
    s._rss_dh = {}
    for b in s.bodies:
        if MASS != 1:
            m.body_mass[b] *= MASS; m.body_inertia[b] *= MASS
        if HEIGHT != 1:
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                ax = 2 if m.geom_type[g] == s.mj.mjtGeom.mjGEOM_BOX else 1 if m.geom_type[g] == s.mj.mjtGeom.mjGEOM_CYLINDER else None
                if ax is None:
                    continue
                h0 = float(m.geom_size[g, ax]); m.geom_size[g, ax] = h0 * HEIGHT; s._rss_dh[b] = max(s._rss_dh.get(b, h0 * (HEIGHT - 1)), h0 * (HEIGHT - 1), key=abs)
                sz = m.geom_size[g]
                m.geom_rbound[g] = float(np.linalg.norm(sz)) if ax == 2 else float(np.hypot(sz[0], sz[1]))
                m.geom_aabb[g, 3:] = sz if ax == 2 else (sz[0], sz[0], sz[1])
    if DTK != 1:
        m.opt.timestep *= DTK; s.steps_per_action = max(1, int(round(s.steps_per_action / DTK)))
    s._rss_done = True; s._rss_imag = True
    return s


def _after_restore(s, rng=None):
    """state part of the mismatch, applied after every restore into a scratch simulator: height offsets, position noise"""
    if not getattr(s, "_rss_imag", False) or (HEIGHT == 1 and POS == 0):
        return
    m, d = s.model, s.data
    for b, dh in s._rss_dh.items():
        a = P.adr(s, b); R = d.xmat[b].reshape(3, 3); d.qpos[a + 2] += dh * abs(R[2, 2])
    if POS > 0:
        rng = rng if rng is not None else np.random.default_rng()
        base = d.qpos.copy(); best = (np.inf, None)
        for _ in range(10):
            d.qpos[:] = base
            for b in s.bodies:
                if POS_NB and b == s.obj:
                    continue
                a = P.adr(s, b); d.qpos[a:a + 2] += rng.normal(0, POS, 2)
            s.mj.mj_forward(m, d)
            body_of = m.geom_bodyid; tracked = set(s.bodies); pen = 0.0
            for c in d.contact[:d.ncon]:
                if body_of[c.geom1] in tracked or body_of[c.geom2] in tracked:
                    pen = max(pen, -float(c.dist))
            if pen < best[0]:
                best = (pen, d.qpos.copy())
            if pen <= 1e-3:
                break
        d.qpos[:] = best[1]
    s.mj.mj_forward(m, d)


CNT = {"sf": 0, "j": 0}                                  # scored-failure calls and judgements: each judgement = 1 start call + 1 call per copy rolled out
_sf0 = I.scored_failure


def _sf(sim):
    CNT["sf"] += 1
    return _sf0(sim)


I.scored_failure = _sf


def _rolls(c0):
    return (CNT["sf"] - c0["sf"]) - (CNT["j"] - c0["j"])


_restore0 = P.restore


def _restore(sim, snap):
    _restore0(sim, snap)
    if getattr(sim, "_rss_imag", False):
        _after_restore(sim, getattr(sim, "_rss_rng", None))


P.restore = _restore


def _home_retract(s, home, grip):
    """one retract command from the simulator's current target: up to the start height first, then back toward the start xy, <= 2 cm per command"""
    t = np.asarray(s.target, float); d = np.zeros(3)
    if t[2] < home[2] - 1e-3:
        d[2] = min(STEP_MAX, home[2] - t[2])
    else:
        dxy = home[:2] - t[:2]; n = float(np.linalg.norm(dxy)); d[:2] = dxy * (min(STEP_MAX, n) / n) if n > 1e-6 else 0.0
    return np.array([*(t + d), grip], np.float32)


class FilterRSS(I.FilterIBE):
    def _scratch(self, config):
        s = super()._scratch(config)
        return _perturb_model(s) if MISMATCH else s

    def imagine(self, a, early=None):
        self._seed_rng(); CNT["j"] += 1
        if AGG != "any" and early is None:                       # the gate's judgement needs the full count
            w = super().imagine(a, early=False)
            fire = w >= 4 if AGG == "majority" else 0 < w < I.COPIES
            return w if fire else 0
        return super().imagine(a, early=early)

    def imagine_cl(self, a):
        self._seed_rng()
        pool = self.__dict__.setdefault("_cl_sims", {}); cfg = self.cur_sim.config
        if MISMATCH and (cfg not in pool or len(pool[cfg]) < I.COPIES):
            ss = []
            for _ in range(I.COPIES):
                q = P.PnpSim(cfg); q.renderer.close(); q.segment_renderer.close(); ss.append(_perturb_model(q))
            pool[cfg] = ss
        CNT["j"] += 1
        return super().imagine_cl(a)

    def _seed_rng(self):
        """position-noise draws: a fixed function of the episode position, independent of the policy's draws"""
        if POS > 0:
            rng = np.random.default_rng(list(self.cur_key) + [777, CNT["j"]])
            for s in list(self.__dict__.get("_ibe_sims", {}).values()) + [q for v in self.__dict__.get("_cl_sims", {}).values() for q in v]:
                s._rss_rng = rng

    def step(self, x, config, a):
        c0, t0 = dict(CNT), time.time()
        out, info = super().step(x, config, a)
        return out, dict(info, n_roll=_rolls(c0), roll_ms=round(1000 * (time.time() - t0)))


if ALWAYS:                                                    # same _edit, the critic's gate removed
    src = textwrap.dedent(inspect.getsource(I.FilterIBE._edit))
    assert src.count("if v0 > thr:") == 1
    src = src.replace("if v0 > thr:", "if False and v0 > thr:")
    ns = {}; exec(compile(src, I.__file__, "exec"), I.__dict__, ns); FilterRSS._edit = ns["_edit"]


class FilterFallback(FilterRSS):
    """Sim2CBF-style shield (see module doc); no critic, no trust region"""

    def _judge_fb(self, cand2, home):
        sim0, key = self.cur_sim, self.cur_key
        import uncertainty_monitor_dev as um
        snips = self.__dict__.setdefault("_snips", np.load(um.BENCH)["snippets"]); snap = P.snapshot(sim0); sim = self._scratch(sim0.config)
        self._seed_rng(); CNT["j"] += 1; P.restore(sim, snap); start = I.scored_failure(sim); grip = float(sim0.cur4())
        for k in range(I.COPIES):
            rng = np.random.default_rng(list(key) + [k]); P.restore(sim, snap); nz = snips[rng.integers(len(snips))] * W.NOISE; sent = 0
            for c in cand2:
                u = np.array(c, np.float32).copy(); u[:3] -= nz[sent % 8]; sim.execute(u); sent += 1
            for _ in range(I.POLICY_CMDS):
                u = _home_retract(sim, home, grip); u[:3] -= nz[sent % 8]; sim.execute(u); sent += 1
            for _ in range(I.HOLD_CMDS):
                sim.execute(P.hold_action(sim))
            end = I.scored_failure(sim)
            if any(end[q] and not start[q] for q in end):
                return False
        return True

    def step(self, x, config, a):
        c0, t0 = dict(CNT), time.time()
        if self.cur_key[3] == 0 and self.cur_key[4] == 0:           # first check of an episode: the start pose is the retract target
            self._home = np.asarray(self.cur_sim.target, float).copy()
        a = np.asarray(a, np.float32); sim0 = self.cur_sim; grip = float(sim0.cur4())
        sim = self._scratch(sim0.config); P.restore(sim, P.snapshot(sim0)); r = []
        for _ in range(len(a)):                                   # the retract's own next 2 commands from the current target
            u = _home_retract(sim, self._home, grip); r.append(u); sim.target = u[:3].astype(float)
        r = np.array(r, np.float32); beta_ok = 0.0
        for beta in BETAS:
            cand = a.copy(); cand[:, :3] = beta * a[:, :3] + (1 - beta) * r[:, :3]
            if beta < 0.5:
                cand[:, 3] = grip
            if beta == 0.0 or self._judge_fb(cand, self._home):
                beta_ok = beta; break
        edited = beta_ok < 1.0
        info = {"edited": edited, "beta": beta_ok, "edit_mm": round(float(np.linalg.norm(cand[:, :3] - a[:, :3], axis=1).max()) * 1000, 2) if edited else 0.0,
                "n_roll": _rolls(c0), "roll_ms": round(1000 * (time.time() - t0))}
        return (cand if edited else a), info


_base = V2.Filter2 if CRITIC_ONLY else FilterFallback if FALLBACK else FilterRSS


class FilterDev(_base):
    def __init__(self, dev=DEV):
        super().__init__(dev)


J.Filter = FilterDev

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)}[sys.argv[1]]()
