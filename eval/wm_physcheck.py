"""Diagnostic 2 for the in-context world model (pnp_protocol state_filter_v2.wm_gso.in_context_wm 'diagnostic 2: which hidden properties
change outcomes (simulator)'; user 2026-12-03 "yes ... run diagnostics 1 and 2"). Before building another in-context model: which
per-object properties, if wrong, flip the simulator copies' verdict on the filter's decisions?
Per site layout: fresh task episodes of the scripted policy (1x execution noise, as wm_site.record); at decisions where the hand is near an
object (wm_site's criterion), up to NDEC per episode, the planned 2 s move (wm_site._variant kind 0: the chunk, the policy carrying on,
hold) is run as 8 copies (8 execution-noise draws, shared by every condition = paired) under each condition below. Readout per decision
and condition: number of failing copies (wm_gso.new_failures). Per-object draws are fixed per decision (the 'world'), all objects.
MuJoCo contact friction is the element-wise MAX of the two geoms' (all geoms here have 1.0), so lowering only an object's friction
changes only object-object contacts; 'all geoms' conditions scale every geom (table, fingers, objects) as the adapter studies did.
  run <layout> <seed0> <episodes> <procs>   -> results/program_b/wm_gso/physcheck/<layout>.jsonl
usage: PNP_NOBJ=8 PNP_VARY=1 SITE_LAYOUT=h05 python3 eval/wm_physcheck.py run h05 320000 12 10"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_site as WS  # noqa: E402  (registers the layout from SITE_LAYOUT)
import pnp_task as P  # noqa: E402
import wm_gso as G  # noqa: E402

OUT = Path(os.environ.get("PHYSCHECK_OUT", G.OUT / "physcheck"))
NDEC, NCOPY = 6, 8
LO, HI = np.log(0.5), np.log(2.0)
CONDS = ["nominal", "nominal_b", "stageB_obj_fm", "obj_f_logU", "obj_m_logU", "obj_f_x0.5", "obj_f_x2", "obj_m_x0.5", "obj_m_x2",
         "all_f_x0.5", "all_f_x2", "com_up", "com_down", "com_side", "draw_com", "draw_com_mass"]
if os.environ.get("PHYSCHECK_CONDS"):                                   # subset (quick follow-ups); nominal must stay first
    CONDS = os.environ["PHYSCHECK_CONDS"].split(",")


def _apply(sim, cond, r):
    """modify sim.model for one condition; returns the saved arrays to restore"""
    m = sim.model; sv = (m.geom_friction.copy(), m.body_mass.copy(), m.body_inertia.copy(), m.body_ipos.copy(), m.body_sameframe.copy(),
                         m.body_simple.copy(), m.dof_simplenum.copy())
    if cond.startswith("com_") or cond.startswith("draw_com"):         # MuJoCo skips body_ipos for bodies flagged 'inertial frame = body
        for b in sim.bodies:                                            # frame' (primitives here): clear the flags, else COM shifts do nothing
            m.body_sameframe[b] = 0; m.body_simple[b] = 0; m.dof_simplenum[m.body_dofadr[b]:m.body_dofadr[b] + m.body_dofnum[b]] = 0
    bods = list(sim.bodies); n = len(bods)
    fo = lambda b, f: m.geom_friction.__setitem__((slice(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]), 0),
                                                   m.geom_friction[m.body_geomadr[b]:m.body_geomadr[b] + m.body_geomnum[b], 0] * f)

    def mo(b, k):
        m.body_mass[b] *= k; m.body_inertia[b] *= k
    if cond in ("stageB_obj_fm", "obj_f_logU", "obj_m_logU"):
        dr = np.exp(r.uniform(LO, HI, (n, 2)))
        for i, b in enumerate(bods):
            if cond != "obj_m_logU":
                fo(b, dr[i, 0])
            if cond != "obj_f_logU":
                mo(b, dr[i, 1])
    elif cond.startswith("obj_f_x"):
        for b in bods:
            fo(b, float(cond[7:]))
    elif cond.startswith("obj_m_x"):
        for b in bods:
            mo(b, float(cond[7:]))
    elif cond.startswith("all_f_x"):
        m.geom_friction[:, 0] *= float(cond[7:])
    elif cond.startswith("draw_com"):                                    # random per-object draw: COM up/down +-30% of half-height,
        st = G.static2(sim)                                             # sideways 0-30% of the smaller half-width; + mass x logU[0.5, 2]
        for i, b in enumerate(bods):
            he = st[i, 0:3]; a = r.uniform(0, 2 * np.pi)
            m.body_ipos[b, 2] += r.uniform(-0.3, 0.3) * he[2]
            m.body_ipos[b, :2] += r.uniform(0, 0.3) * min(he[0], he[1]) * np.array([np.cos(a), np.sin(a)])
            if cond == "draw_com_mass":
                mo(b, float(np.exp(r.uniform(LO, HI))))
    elif cond.startswith("com_"):
        st = G.static2(sim)                                             # rows = sim.bodies: half-extents 0:3
        for i, b in enumerate(bods):
            he = st[i, 0:3]
            if cond == "com_up":
                m.body_ipos[b, 2] += 0.3 * he[2]
            elif cond == "com_down":
                m.body_ipos[b, 2] -= 0.3 * he[2]
            else:
                a = r.uniform(0, 2 * np.pi); m.body_ipos[b, :2] += 0.3 * min(he[0], he[1]) * np.array([np.cos(a), np.sin(a)])
    return sv


def _restore(sim, sv):
    m = sim.model; m.geom_friction[:], m.body_mass[:], m.body_inertia[:], m.body_ipos[:], m.body_sameframe[:], m.body_simple[:], m.dof_simplenum[:] = sv


def job(args):
    import uncertainty_monitor_dev as um
    import pnp_wm as W
    config, seed = args; r = np.random.default_rng([20261203, 9, int(seed)]); snips = np.load(um.BENCH)["snippets"]
    sim = P.PnpSim(config); rec = []
    res = P.run_episode(sim, seed, W.NOISE, rec)
    near = []
    for k, d in enumerate(rec):
        sim.restore(d["snap"]); hp = sim.data.site_xpos[sim.site]; pos = sim.data.xpos[sim.bodies]
        if np.min(np.linalg.norm(pos[:, :2] - hp[:2], axis=1)) < 0.08 and hp[2] < P.TABLE_Z + 0.18:
            near.append(k)
    pick = sorted(r.choice(near, min(NDEC, len(near)), replace=False).tolist()) if near else []
    rows = []
    for k in pick:
        d = rec[k]; dseed = int(r.integers(1 << 30))
        nzs = [np.concatenate([snips[r.integers(len(snips))][:8] for _ in range(3)])[:WS.WIN] * W.NOISE for _ in range(2 * NCOPY)]
        cs = [int(r.integers(1 << 30)) for _ in range(2 * NCOPY)]
        row = {"layout": config, "seed": int(seed), "decision": int(k)}
        for cond in CONDS:
            sv = _apply(sim, cond, np.random.default_rng([dseed, CONDS.index(cond)]))
            try:
                off = NCOPY if cond == "nominal_b" else 0
                f = [bool(WS._variant(sim, d, nzs[off + c], 0, None, np.random.default_rng(cs[off + c]))[2].any()) for c in range(NCOPY)]
            finally:
                _restore(sim, sv)
            row[cond] = int(sum(f))
        rows.append(row)
    sim.renderer.close(); sim.segment_renderer.close()
    return {"seed": int(seed), "fail": int(res["fail"]), "rows": rows}


def run(config, seed0, n, procs):
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); f = OUT / f"{config}.jsonl"; nr = 0
    with mp.get_context("spawn").Pool(procs) as pool, open(f, "w") as fh:
        for i, g in enumerate(pool.imap_unordered(job, [(config, s) for s in range(seed0, seed0 + n)], chunksize=1)):
            for row in g["rows"]:
                fh.write(json.dumps(row) + "\n"); nr += 1
            fh.flush()
            print(config, "episodes", i + 1, "of", n, "decisions", nr, "wall_s", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]), int(a[3]), int(a[4]))
