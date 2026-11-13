"""CPU reference for the resting-state fields of warp_label.py (run in dp_venv, the real PnpSim on mujoco 3.13): the same
states, shifts and draws as pnp_chunk.label_job / warp_label.py (play runs), and at the end of the hold branch and of every
do-undo branch the fields of state_fields.py (face, support, speed, angspeed) from CPU MuJoCo, + u.

  cd <repo> && dp_venv/bin/python -B eval/warp_label/cpu_state_reference.py <keys> [procs] [out dir]
     default out: results/program_b/pnp_v1/labels_state_cpu_ref/"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402


def out_dir():
    import pnp_wm as W
    return Path(sys.argv[3]) if len(sys.argv) > 3 else W.V1 / "labels_state_cpu_ref"


def fields(sim):
    import pnp_task as P
    import state_fields as SF
    if not hasattr(sim, "_roles"):
        sim._roles = SF.roles(sim.model, sim.bodies)
    geom_role, dof = sim._roles; d = sim.data; p = P.poses(sim); n = d.ncon
    sup = SF.support(geom_role, 1, len(sim.bodies), np.zeros(n, int), np.array(d.contact.geom[:n]).reshape(n, 2), np.array(d.contact.dist[:n]), p[None, :, 2], P.TABLE_Z)[0]
    sp, an = SF.speeds(d.qvel, dof)
    return p, SF.face(p[:, 3:]), sup, sp, an


def job(key):
    import lookahead_check as la
    import pnp_chunk as C
    import pnp_task as P
    import pnp_undo as U
    import pnp_wm as W
    import uncertainty_monitor_dev as um
    assert not C.WIDE
    e, config, k = key; out = out_dir() / C.label_file(key).name
    if out.exists():
        return "exists"
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([C.SEED, P.CONFIGS.index(config), e, k]); plan = S["plan16"][i].astype(np.float32)
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-C.SHIFT, C.SHIFT, (C.K_SHIFT, 3))]).astype(np.float32)
    chunks = [C.shifted(plan[1:9], x) for x in d]; snippets = np.load(um.BENCH)["snippets"]; start = plan[0]; B, nb = 1 + len(chunks), len(sim.bodies)
    face = np.zeros((B, U.N, nb), np.int8); sup = np.zeros((B, U.N, nb), np.int8); sp = np.zeros((B, U.N, nb), np.float16); an = np.zeros((B, U.N, nb), np.float16)
    u = np.zeros((len(chunks), U.N, nb), np.float16); pose = np.zeros((B, U.N, nb, 7), np.float32)
    for n in range(U.N):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
        W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(seed))
        for _ in range(2 * len(chunks[0]) + P.HOLD):
            sim.execute(P.hold_action(sim))
        ph, face[0, n], sup[0, n], sp[0, n], an[0, n] = fields(sim); pose[0, n] = ph
        for kk, ch in enumerate(chunks):
            W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(seed)); C.do_undo(sim, start, ch, nz)
            pd, face[1 + kk, n], sup[1 + kk, n], sp[1 + kk, n], an[1 + kk, n] = fields(sim)
            u[kk, n] = U.obj_dist(pd, ph); pose[1 + kk, n] = pd
    moved = u.astype(np.float32) > U.TOL; tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, d=d, c=moved.sum(1).astype(int), g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]), moved=moved, u=u, copies=U.N,
             face=face, support=sup, speed=sp, angspeed=an, pose=pose)
    tmp.replace(out)
    return "ok"


if __name__ == "__main__":
    import multiprocessing as mp
    keys = KY.parse(sys.argv[1]); procs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    out_dir().mkdir(parents=True, exist_ok=True); t0 = time.time(); done = 0
    with mp.get_context("spawn").Pool(procs) as pool:
        for r in pool.imap_unordered(job, keys, chunksize=1):
            done += 1
            if done % 20 == 0 or done == len(keys):
                print(f"{done}/{len(keys)} wall_s {time.time() - t0:.0f}", flush=True)
    print("DONE", len(keys), "states, procs", procs, "wall_s", round(time.time() - t0, 1), "->", out_dir(), flush=True)
