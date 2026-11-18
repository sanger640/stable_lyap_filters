"""State world-model data (state-first, user 2026-11-14): the futures of pnp_wm._data_job (same rng, perception shift, H8 / H15,
FRAME_INDEX) recorded as object poses + hand target instead of images. CPU pool, no rendering.
  state s = per object (padded to 4): position (3) + quaternion (4), then hand target (3) + gripper command (1)  -> 32 numbers
usage: PNP_VARY=1 python3 eval/pnp_sdata.py data | dec <tag>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

OUT = ROOT / "results/program_b/pnp_vary_state"; VARY = ROOT / "results/program_b/pnp_vary"


NOBJ = int(os.environ.get("PNP_NOBJ", 4))          # max objects (pad; user 2026-11-18: 8 for clutter); per object: pos 3, quat 4, linvel 3, angvel 3 | size 3, box, cylinder, exists
DIM = NOBJ * 13 + 4                                 # state length (56 for 4 objects)


def static(config):
    """per object: half extents (m), shape one-hot (box, cylinder), exists -> (NOBJ, 6)"""
    c = P.CFG[config]; out = np.zeros((NOBJ, 6), np.float32); hx, hy, hz = c["half"]
    out[0] = [hx, hy, hz, c["shape"] == "box", c["shape"] == "cylinder", 1]
    for n, nb in enumerate(P.nbs(config)[:NOBJ - 1]):        # layouts with more neighbours than slots are only usable with a larger PNP_NOBJ
        nx, ny, nz = nb["half"]; out[1 + n] = [nx, ny, nz, nb["shape"] == "box", nb["shape"] == "cylinder", 1]
    return out


def state(sim):
    """-> (NOBJ * 13 + 4,) float32: per object pos, quat, linear velocity (world), angular velocity (free-joint qvel), then hand target, gripper"""
    o = np.zeros((NOBJ, 13), np.float32); o[:, 3] = 1.0; q = P.poses(sim)
    for n, b in enumerate(sim.bodies):
        dof = sim.model.jnt_dofadr[sim.model.body_jntadr[b]]
        o[n, :7] = q[n]; o[n, 7:13] = sim.data.qvel[dof:dof + 6]
    return np.r_[o.ravel(), np.asarray(sim.target, np.float32), np.float32(-1.0 if sim.gripper > 1.0 else 1.0)].astype(np.float32)


def job(args):
    import lookahead_check as la
    import step3_data as sd
    import uncertainty_monitor_dev as um
    key, split = args; e, config, c = key
    sim = W.cpu_sim(config); snippets = np.load(um.BENCH)["snippets"]
    S = dict(np.load(W.run_file("playv", e, config))); i = int(np.flatnonzero(S["chunk_index"] == c)[0]); plan = S["plan16"][i]
    W.restore_rec(sim, S, i); s0 = state(sim); s0k, fut, acts = [], [], []
    for k in range(W.K):
        hz = "H8" if k % 2 == 0 else "H15"; rng = np.random.default_rng([W.SEED, P.CONFIGS.index(config), e, c, k]); j = int(rng.integers(64))
        W.restore_rec(sim, S, i); W.perception_shift(sim, rng); s0k.append(state(sim))
        cmds = la.horizon_actions(plan, hz, la.noise_for(snippets, j) * W.NOISE); f = []
        for t, a in enumerate(cmds):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                f.append(state(sim))
        fut.append(f); acts.append(cmds)
    return dict(key=key, split=split, s0=s0, s0k=np.stack(s0k), s=np.array(fut), actions=np.stack(acts), config=P.CONFIGS.index(config), phase=str(S["phase"][i]))


def data():
    sel = sorted(((int(a), b, int(c)), v) for (a, b, c), v in ((k.split(":"), v) for k, v in json.loads((VARY / "selection.json").read_text()).items()))
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); rows = W.pool_map(job, sel, 31, 500, "sdata")
    for split in ("train", "val"):
        R = [r for r in rows if r["split"] == split]
        np.savez(OUT / f"{split}.npz", s0=np.stack([r["s0"] for r in R]), s0k=np.stack([r["s0k"] for r in R]), s=np.stack([r["s"] for r in R]),
                 actions=np.stack([r["actions"] for r in R]), config=np.array([r["config"] for r in R]), phase=np.array([r["phase"] for r in R]),
                 key=np.array([f"{r['key'][0]}:{r['key'][1]}:{r['key'][2]}" for r in R]))
    W.log("sdata", len(rows), "wall_s", round(time.time() - t0, 1))


def dec_job(args):
    e, c, p = args; sim = W.cpu_sim(c); S = dict(np.load(p)); out = []
    for i in range(len(S["chunk_index"])):
        W.restore_rec(sim, S, i); out.append(state(sim))
    return e, c, np.stack(out)


def dec(tag):
    """the state of every decision of a tag (rows as pnp_wm.encode / decisions)"""
    res = {(e, c): s for e, c, s in W.pool_map(dec_job, W.episodes(tag), 31)}; Z, meta = [], []
    for e, c, p in W.episodes(tag):
        s = res[(e, c)]; Z.append(s); meta += [(e, P.CONFIGS.index(c), i) for i in range(len(s))]
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT / f"dec_{tag}.npz", z=np.concatenate(Z), meta=np.array(meta)); W.log("sdata dec", tag, len(meta))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"data": data, "dec": lambda: dec(a[1])}[a[0]]()
