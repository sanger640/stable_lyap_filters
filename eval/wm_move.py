"""Moving-hand world-model data (pnp_protocol state_filter_v2 wm_topple_diagnosis.moving_hand, user 2026-11-28: "yes do the moving-hand
data after round 3"). Why: with WM err12s inside C10g, the imagined copies now see most failures but judge the EDITED move safe when it is
not (17 of 20 missed episodes); every new WM sample so far held the hand still, while task failures are pushes by the moving hand or the
carried object. One change vs round 1-3 collection (eval/wm_err.py cands): after the snapshot the hand KEEPS MOVING along the play agent's
own plan from that snapshot (16 commands = 1.6 s, with the play's own execution-noise snippets), then holds 0.4 s; candidate 1 has no
kick, candidate 2 the same object kick as before. Task-agnostic: generic play, no task, no failure labels; selection by model error.
  cands [procs]  play v2 on w000-w049, NEW seeds 110066-110087 -> results/program_b/wm_diag/candsm.npz (wm_lean format)
  select         score with wm_err123s.pt (round 3), 4000 largest errors added to err123 -> err123m.npz (16000); selectm.json
  cmp            Fig. A / play gate / own-data fits: err12s, err123s, err123m (WME_TAG=_move)
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 PNP_VARY=1 GP_STOP_AT_FAIL=1 JF_SUFFIX=_C10g PNP_ARM=chunk python3 eval/wm_move.py cands|select"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import wm_shape as WS  # noqa: E402  (registers the 50 resized layouts before anything imports pnp_sjf)

P = WS.P
OUT = WS.OUT
SEEDS = range(110066, 110088)
MOVE, HOLD, W_KICK, V_KICK, KEEP = 16, 4, 4.0, 0.3, 4000


def job(config):
    import uncertainty_monitor_dev as um
    import pnp_ibe as IB
    import generic_play as G
    J = IB.J; SD = J.SD
    ci = P.ALL_CONFIGS.index(config); sim = J.W.cpu_sim(config); rng = np.random.default_rng([20261128, 9, ci])
    snippets = np.load(um.BENCH)["snippets"]
    X, U, meta = [], [], []
    for seed in SEEDS:
        rec = []
        G.episode(sim, seed, 1.0, rec)
        for r in rec:
            plan = np.asarray(r["plan"], np.float32)
            if len(plan) < MOVE:
                plan = np.vstack([plan, np.repeat(plan[-1:], MOVE - len(plan), 0)])
            for kick in (False, True):
                P.restore(sim, r["snap"]); m, d = sim.model, sim.data
                tok = int(rng.integers(len(sim.bodies))); b = sim.bodies[tok]
                if kick:
                    dof = m.jnt_dofadr[m.body_jntadr[b]]
                    wdir = rng.normal(size=3); wdir /= np.linalg.norm(wdir); w = wdir * rng.uniform(0, W_KICK)
                    ang = rng.uniform(0, 2 * np.pi); v = np.array([np.cos(ang), np.sin(ang), 0.0]) * rng.uniform(0, V_KICK)
                    q = d.qpos[P.adr(sim, b) + 3:P.adr(sim, b) + 7]; Rm = np.zeros(9); sim.mj.mju_quat2Mat(Rm, q)
                    d.qvel[dof:dof + 3] += v; d.qvel[dof + 3:dof + 6] += Rm.reshape(3, 3).T @ w
                    sim.mj.mj_forward(m, d)
                nz = np.vstack([snippets[rng.integers(len(snippets))][:8], snippets[rng.integers(len(snippets))][:8]])
                t0 = P.tilts(sim).copy(); xs = [SD.state(sim)]; us = []
                for c in range(MOVE + HOLD):
                    if c < MOVE:
                        u = plan[c].copy(); u[:3] -= nz[c]
                    else:
                        u = P.hold_action(sim)
                    us.append(np.asarray(u, np.float32)[:4]); sim.execute(u)
                    if c % 2 == 1:
                        xs.append(SD.state(sim))
                X.append(np.stack(xs)); U.append(np.stack(us))
                tl = P.tilts(sim); z = np.array([sim.data.xpos[bb][2] for bb in sim.bodies])
                new = (tl >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG) | (z < P.TABLE_Z - 0.02)
                tk = int(np.argmax(tl * new)) if new.any() else tok          # the object that newly failed, else the kicked / drawn one
                meta.append((tk, float(new.any()), seed, r["k"], float(kick)))
    return config, ci, np.stack(X), np.stack(U), np.array(meta)


def cands(procs=8):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        res = sorted(pool.imap_unordered(job, WS.NAMES), key=lambda r: r[1])
    X = np.concatenate([r[2] for r in res]); U = np.concatenate([r[3] for r in res]); cfg = np.concatenate([np.full(len(r[2]), r[1]) for r in res])
    M = np.concatenate([r[4] for r in res])
    np.savez(OUT / "candsm.npz", X=X, U=U, cfg=cfg, tok=M[:, 0], toppled=M[:, 1], seed=M[:, 2], chunk=M[:, 3], kick=M[:, 4])
    print("candidates", X.shape, "new failure share", round(float(M[:, 1].mean()), 3), "no kick", round(float(M[M[:, 4] == 0, 1].mean()), 3),
          "kick", round(float(M[M[:, 4] == 1, 1].mean()), 3), flush=True)


def select():
    import wm_err as WE
    d = np.load(OUT / "candsm.npz"); e = WE._score(OUT / "wm_err123s.pt", d["X"], d["U"], d["cfg"].astype(int)); top = np.argsort(-e)[:KEEP]
    b = np.load(OUT / "err123.npz"); keys = list(b.files)
    np.savez(OUT / "err123m.npz", **{k: np.concatenate([b[k], d[k][top]]) for k in keys})
    tp = d["toppled"].astype(bool); kk = d["kick"].astype(bool)
    out = {"candidates": int(len(e)), "new_failure_share_pool": round(float(tp.mean()), 4), "new_failure_share_top": round(float(tp[top].mean()), 4),
           "kick_share_top": round(float(kk[top].mean()), 4), "err_median": round(float(np.median(e)), 3), "threshold": round(float(e[top[-1]]), 3)}
    (OUT / "selectm.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def cmp():
    """wm_diag analyse + Fig. A + gates + fits for round 3 vs moving hand, via wm_err.cmp (env WME_TAG=_move WME_ARMS WME_FITS)"""
    import wm_diag as WD
    WD.TAG = "_move"; WD.MODELS = {"wm_err12s": OUT / "wm_err12s.pt", "wm_err123s": OUT / "wm_err123s.pt", "wm_err123m": OUT / "wm_err123m.pt"}
    import wm_err as WE
    WE.cmp()


if __name__ == "__main__":
    a = sys.argv[1:]
    {"cands": lambda: cands(int(a[1]) if len(a) > 1 else 8), "select": select, "cmp": cmp}[a[0]]()
