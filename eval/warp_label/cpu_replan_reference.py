"""CPU references for warp_label.py --error-model replan (run in dp_venv, the real PnpSim on mujoco 3.13).

  chunks <tag> <keys | all> <copies> <out.npz> [procs]
       per decision and copy the driver's re-planned chunk exactly as pnp_wm.truth_job gets it (W.restore_rec;
       W.expert_at(sim, S, i, episode, rng).plan(sim)[:8]) with rng = default_rng(perception seed of warp_label's stream)
       -> one array (copies, 8, 4) per key "episode:layout:chunk"
  labels <keys> [procs] [out dir]
       the whole replan label of play states on the CPU (same draws; hold branch, K do-undo branches of the copy's own
       re-planned chunk + d[k], resting-state fields) -> results/program_b/pnp_v1/labels_replan_cpu_ref/
  cd <repo> && dp_venv/bin/python -B eval/warp_label/cpu_replan_reference.py ..."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402
import warp_label as WL  # noqa: E402

MODE = sys.argv[1]
TAG = sys.argv[2] if MODE == "chunks" else "play"
COPIES = int(sys.argv[4]) if MODE == "chunks" else 16


def draws(key, n):
    """warp_label.prep's stream: shifts d, then per copy the perception seed and the snippet index"""
    import pnp_chunk as C
    e, config, k = key; rng = np.random.default_rng(WL.seed_seq(TAG, config, e, k))
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-C.SHIFT, C.SHIFT, (C.K_SHIFT, 3))]).astype(np.float32)
    sj = [(int(rng.integers(2 ** 31)), int(rng.integers(64))) for _ in range(n)]
    return d, sj


def chunk_job(key):
    import pnp_wm as W
    e, config, k = key; sim = W.cpu_sim(config); S = dict(np.load(W.run_file(TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0]); out = []
    for seed, _ in draws(key, COPIES)[1]:
        W.restore_rec(sim, S, i); out.append(W.expert_at(sim, S, i, e, np.random.default_rng(seed)).plan(sim)[:8])
    return "%d:%s:%d" % key, np.array(out, np.float32)


def out_dir():
    import pnp_wm as W
    return Path(sys.argv[4]) if len(sys.argv) > 4 else W.V1 / "labels_replan_cpu_ref"


def label_job(key):
    import lookahead_check as la
    import cpu_state_reference as R
    import pnp_chunk as C
    import pnp_task as P
    import pnp_undo as U
    import pnp_wm as W
    import uncertainty_monitor_dev as um
    e, config, k = key; out = out_dir() / C.label_file(key).name
    if out.exists():
        return "exists"
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0]); plan = S["plan16"][i].astype(np.float32)
    d, sj = draws(key, U.N); snippets = np.load(um.BENCH)["snippets"]; start = plan[0]; B, nb = 1 + len(d), len(sim.bodies)
    face = np.zeros((B, U.N, nb), np.int8); sup = np.zeros((B, U.N, nb), np.int8); sp = np.zeros((B, U.N, nb), np.float16); an = np.zeros((B, U.N, nb), np.float16)
    u = np.zeros((len(d), U.N, nb), np.float16); pose = np.zeros((B, U.N, nb, 7), np.float32); chs = []
    for n, (seed, j) in enumerate(sj):
        nz = la.noise_for(snippets, j) * W.NOISE
        W.restore_rec(sim, S, i); ch0 = W.expert_at(sim, S, i, e, np.random.default_rng(seed)).plan(sim)[:8].astype(np.float32); chs.append(ch0)
        for _ in range(2 * 8 + P.HOLD):
            sim.execute(P.hold_action(sim))
        ph, face[0, n], sup[0, n], sp[0, n], an[0, n] = R.fields(sim); pose[0, n] = ph
        for kk, x in enumerate(d):
            W.restore_rec(sim, S, i); C.do_undo(sim, start, C.shifted(ch0, x), nz)
            pd, face[1 + kk, n], sup[1 + kk, n], sp[1 + kk, n], an[1 + kk, n] = R.fields(sim); pose[1 + kk, n] = pd; u[kk, n] = U.obj_dist(pd, ph)
    moved = u.astype(np.float32) > U.TOL; tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, d=d, c=moved.sum(1).astype(int), g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]), moved=moved, u=u, copies=U.N,
             face=face, support=sup, speed=sp, angspeed=an, pose=pose, chunks=np.array(chs), error_model="replan")
    tmp.replace(out)
    return "ok"


if __name__ == "__main__":
    import multiprocessing as mp
    t0 = time.time()
    if MODE == "chunks":
        keys = WL.tag_keys(TAG) if sys.argv[3] == "all" else KY.parse(sys.argv[3]); procs = int(sys.argv[6]) if len(sys.argv) > 6 else 8
        with mp.get_context("spawn").Pool(procs) as pool:
            res = dict(pool.imap_unordered(chunk_job, keys, chunksize=4))
        np.savez(sys.argv[5], **res); print("DONE chunks", len(res), "decisions x", COPIES, "copies, wall_s", round(time.time() - t0, 1), "->", sys.argv[5])
    else:
        keys = KY.parse(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 8; out_dir().mkdir(parents=True, exist_ok=True)
        with mp.get_context("spawn").Pool(procs) as pool:
            for n, _ in enumerate(pool.imap_unordered(label_job, keys, chunksize=1)):
                if n % 10 == 9:
                    print(n + 1, "/", len(keys), "wall_s", round(time.time() - t0), flush=True)
        print("DONE labels", len(keys), "states, wall_s", round(time.time() - t0, 1), "->", out_dir(), flush=True)
