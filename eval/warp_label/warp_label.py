"""pnp_chunk.label_job on mujoco_warp: the chunk labels (undo test, 16 noisy copies with common draws) for many states at once.

Per state (key = (episode, layout, chunk index) of pnp_wm.load_selection, state from runs/play): the driver's chunk + shifted
copies (the SAME shifts d, perception seeds and snippet indices as pnp_chunk.label_job: same rng, same draw order), and per
copy one hold world + one do-undo world per chunk = 16 x (1 + K) worlds x 46 commands. States of one layout are batched until
the GPU batch (--worlds) is full.
  CPU part (worker processes, this env's MuJoCo): pnp_task.restore of the recorded snapshot + pnp_wm.perception_shift per copy
           (the repo's own functions on a small stand-in for PnpSim) -> per-copy qpos, velocities, controls, warm start
  GPU part: warp_sim.WarpPnp; do-undo = chunk with the snippet, reversed without noise to the start target, 30-command hold;
           hold = 46 commands at the restored target. moved = pnp_undo.obj_dist(do-undo, hold) > TOL per object.
Output: one file per state, the keys and dtypes of pnp_chunk.label_file (d, c, g, chunk, phase, fail0) + moved, u (K, N, objects),
held, copies, and the resting state of every object at the end of every branch (branch 0 = hold, 1..K = the chunks; definitions
in state_fields.py): face, support int8 and speed, angspeed float16, each (1 + K, N, objects), and pose float32 (1 + K, N, objects, 7) = end position + quaternion.

  cd <repo> && env -u PYTHONPATH PYTHONNOUSERSITE=1 <probe python> -B eval/warp_label/warp_label.py <keys> [--wide]
       [--out DIR] [--worlds 4096] [--procs 4] [--overwrite] [--copies N] [--tag gate] [--error-model replan] [--plain]
  --error-model replan: per copy the world is restored WITHOUT a perception shift and the driver re-plans the chunk from the
       copy's perception draw (pnp_wm.expert_at(sim, S, i, episode, default_rng(seed)).plan(sim)[:8], as pnp_wm.truth_job); the K moves
       are that chunk + d[k]; the undo reverses the copy's own chunk to the recorded start target; hold branch = the world as
       recorded. The label rng is the one of shift mode (d, then per copy: perception seed, snippet index), so a copy has the
       same seed and snippet in both modes. Extra keys: chunks (N, 8, 4) the re-planned chunks, seeds, snippet, error_model.
  --plain: one more world per copy = move 0 with the snippet + 30-command hold, no undo (pnp_wm.truth_job's future) ->
       plain_pose (N, objects, 7), plain_fail (N,) = pnp_task.failure of that future.
  keys: all | sub:<n per layout> | a file with one episode:layout:chunk per line
  default DIR: results/program_b/pnp_v1/labels_chunk_warp (wide: labels_chunk_warp_wide)"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT / "eval"), str(ROOT / "src")]
FORBIDDEN = ("labels_chunk", "labels_chunk_wide", "labels_chunk_gt", "labels_chunk2", "labels")
_G = {}


def _init(wide, xmls, copies=None, tag=None, error_model="shift", plain=False, random_moves=0, move_len=8):
    if copies:                                     # more noisy futures per move (2026-11-13); the first 16 draws stay those of the 16-copy labels
        import pnp_undo as U
        U.N = int(copies)
    if wide:
        os.environ["PNP_WIDE"] = "1"               # pnp_chunk reads it at import time
    else:
        os.environ.pop("PNP_WIDE", None)
    import pnp_chunk as C
    import uncertainty_monitor_dev as um
    assert C.WIDE == bool(wide)
    _G.update(xmls=xmls, sims={}, runs={}, snippets=np.load(um.BENCH)["snippets"], wide=wide, tag=tag, error_model=error_model, plain=plain, random_moves=int(random_moves or 0), move_len=int(move_len or 8))


def seed_seq(tag, config, e, k):
    """the label rng of a state: pnp_chunk.label_job's for the play runs; other tags (gate) get their own stream"""
    import pnp_chunk as C
    import pnp_task as P
    return [C.SEED, P.CONFIGS.index(config), e, k] if tag in (None, "play") else [C.SEED, 7, P.CONFIGS.index(config), e, k]


def tag_keys(tag):
    """every decision of every episode of a tag"""
    import pnp_wm as W
    out = []
    for e, c, p in W.episodes(tag):
        with np.load(p) as f:
            out += [(e, c, int(k)) for k in f["chunk_index"]]
    return sorted(out)


def prep(key):
    """the CPU part for one state: pnp_chunk.label_job's draws + the restored, perception-shifted start state of every copy"""
    import lookahead_check as la
    import pnp_chunk as C
    import pnp_task as P
    import pnp_undo as U
    import pnp_wm as W
    import warp_sim as WS
    e, config, k = key
    if config not in _G["sims"]:
        _G["sims"][config] = WS.cpu_shim(config, _G["xmls"][config])
    sim = _G["sims"][config]
    if (e, config) not in _G["runs"]:
        if len(_G["runs"]) > 8:
            _G["runs"].clear()
        _G["runs"][(e, config)] = dict(np.load(W.run_file(_G.get("tag") or W.TRAIN_TAG, e, config)))
    S = _G["runs"][(e, config)]; i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng(seed_seq(_G.get("tag"), config, e, k)); plan = S["plan16"][i].astype(np.float32)
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-C.SHIFT, C.SHIFT, (C.K_SHIFT, 3))]).astype(np.float32)
    if C.WIDE:
        d = np.vstack([np.zeros((1, 3)), rng.uniform(-C.SHIFT, C.SHIFT, (2, 3)), rng.uniform(-C.SHIFT_WIDE, C.SHIFT_WIDE, (3, 3))]).astype(np.float32)
    snap = (S["state"][i], S["target"][i], float(S["gripper"][i]), S["orientation"][i], S["T"][i])
    seeds, js, nzs, qpos, qvel, ctrl, warm, tm, es, chs = [], [], [], [], [], [], [], [], [], []
    replan = _G.get("error_model") == "replan"
    for _ in range(U.N):
        seed = int(rng.integers(2 ** 31)); j = int(rng.integers(64)); nz = la.noise_for(_G["snippets"], j) * W.NOISE
        P.restore(sim, snap)
        if replan:                                 # pnp_wm.truth_job's error model: the world as recorded, the driver re-plans from a fresh perception draw
            chs.append(W.expert_at(sim, S, i, e, np.random.default_rng(seed)).plan(sim)[:8].astype(np.float32)); es.append(np.zeros((len(sim.bodies), 2), np.float32))
        else:                                      # pnp_chunk.label_job's: the recorded chunk in a world moved by the perception draw
            es.append(W.perception_shift(sim, np.random.default_rng(seed))); chs.append(plan[1:9].copy())
        dd = sim.data; seeds.append(seed); js.append(j); nzs.append(np.asarray(nz, np.float32)[:8])
        qpos.append(dd.qpos.copy()); qvel.append(dd.qvel.copy()); ctrl.append(dd.ctrl.copy()); warm.append(dd.qacc_warmstart.copy()); tm.append(dd.time)
    moves = None
    if _G.get("random_moves"):                     # --random-moves R (2026-11-14, SAC value coverage): move 0 = the copy's driver chunk, moves 1..R = random
        R = _G["random_moves"]; rr = np.random.default_rng([C.SEED, 99, P.CONFIGS.index(config), e, k])          # chunks from the start target: 8 steps,
        Lm = _G.get("move_len", 8); steps = rr.uniform(-0.01, 0.01, (R, Lm, 3)).astype(np.float32)               # each <= 1 cm per axis (the policy's own range)
        moves = np.concatenate([plan[0][:3] + np.cumsum(steps, 1), np.full((R, Lm, 1), plan[0][3], np.float32)], 2).astype(np.float32)
        d = np.zeros((1 + R, 3), np.float32)       # no shifts; same per-copy draws as above (perception / snippet)
    held = bool(P.held(sim))                       # the object is in the gripper at the start of the chunk (restored, last copy)
    hold = P.hold_action(sim)                      # float32 [restored target, +-1 for the gripper state]
    return dict(key=key, d=d, plan=plan, phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]), seeds=np.array(seeds), js=np.array(js),
                nz=np.array(nzs)[:, :_G.get("move_len", 8)], qpos=np.array(qpos), qvel=np.array(qvel), ctrl=np.array(ctrl), warm=np.array(warm), time=np.array(tm),
                hold=hold, held=held, gripper=float(sim.gripper), orientation=np.array(sim.orientation), shifts=np.array(es),
                chunks=np.array(chs)[:, :_G.get("move_len", 8)], replan=replan, plain=bool(_G.get("plain")), moves=moves)


def actions_for(st):
    """(N, 1 + K [+ 1], 46, 4) float32 commands of one state: branch 0 = hold, branch 1 + k = do-undo of chunk k (pnp_chunk.do_undo;
    chunk k = the copy's chunk + d[k]), with --plain a last branch = move 0 without the undo (its poses are read after 8 + 30 commands);
    a gripper entry of 0 keeps the gripper (hold_action re-sends the state in force)"""
    import pnp_chunk as C
    import pnp_task as P
    plan, d, N = st["plan"], st["d"], len(st["seeds"]); start, K = plan[0], len(st["d"]); Lm = st["chunks"].shape[1]; L = 2 * Lm + P.HOLD
    A = np.zeros((N, 1 + K + int(st["plain"]), L, 4), np.float32)
    A[:, 0, :, :3] = st["hold"][:3]
    for n in range(N):                                                  # the copy's own chunk: the recorded one (shift) or its re-plan
        for k in range(K):
            ch = C.shifted(st["chunks"][n], d[k]) if k == 0 or st.get("moves") is None else st["moves"][k - 1]
            a = ch.copy(); a[:, :3] -= st["nz"][n]                      # float32, as a[:3] -= nz[j]
            A[n, 1 + k, :Lm] = a; A[n, 1 + k, Lm:2 * Lm - 1] = ch[-2::-1]; A[n, 1 + k, 2 * Lm - 1] = start; A[n, 1 + k, 2 * Lm:, :3] = start[:3]
        if st["plain"]:                                                 # move 0 as pnp_wm.truth_job runs it: chunk with the snippet, then hold where it ended
            A[n, 1 + K, :Lm] = A[n, 1, :Lm]; A[n, 1 + K, Lm:, :3] = A[n, 1, Lm - 1, :3]
    return A


def run_batch(sim, states):
    """states of one layout -> moved (K, N, objects) per state, max nefc seen"""
    import pnp_task as P
    import pnp_undo as U
    W = sim.nworld; per = [actions_for(s) for s in states]; N, B, L = per[0].shape[:3]; n_state = N * B
    assert len(states) * n_state <= W
    A = np.concatenate([a.reshape(n_state, L, 4) for a in per]); rep = lambda x: np.repeat(x, B, axis=0)      # noqa: E731
    cat = lambda f: np.concatenate([f(s) for s in states])                                                    # noqa: E731
    pad = lambda x: np.concatenate([x, x[np.arange(W - len(x)) % len(x)]]) if len(x) < W else x              # noqa: E731
    sim.load(pad(cat(lambda s: rep(s["qpos"]))), pad(cat(lambda s: rep(s["qvel"]))), pad(cat(lambda s: rep(s["ctrl"]))),
             pad(cat(lambda s: rep(s["warm"]))), pad(cat(lambda s: rep(s["time"]))),
             pad(cat(lambda s: np.tile(s["hold"][:3].astype(np.float64), (n_state, 1)))),
             pad(cat(lambda s: np.tile(s["orientation"], (n_state, 1)))), pad(cat(lambda s: np.full(n_state, s["gripper"]))))
    A = pad(A); nefc = 0; plain = bool(states[0]["plain"]); P38 = None
    for t in range(L):
        sim.execute(A[:, t])
        if plain and t == states[0]["chunks"].shape[1] + P.HOLD - 1:                               # pnp_wm.truth_job's end point: the chunk + the 30-command hold
            P38 = sim.poses()[:len(states) * n_state].reshape(len(states), N, B, -1, 7)[:, :, B - 1]
        if t % 6 == 5:
            nefc = max(nefc, int(sim.d.nefc.numpy().max()))
    P_, face, sup, sp, an = sim.end_state(); S_ = len(states)
    Bk = B - int(plain)                                                 # hold + the K do-undo branches
    P_ = P_[:S_ * n_state].reshape(S_, N, B, -1, 7)[:, :, :Bk]
    br = lambda x, t: np.moveaxis(x[:S_ * n_state].reshape(S_, N, B, -1)[:, :, :Bk], 2, 1).astype(t)           # noqa: E731  -> (states, 1 + K, N, objects)
    face, sup, sp, an = br(face, np.int8), br(sup, np.int8), br(sp, np.float16), br(an, np.float16)
    out = []
    for s in range(S_):
        u = np.stack([[U.obj_dist(P_[s, n, 1 + k], P_[s, n, 0]) for n in range(N)] for k in range(Bk - 1)])   # (K, N, objects)
        out.append(dict(plain_pose=None if P38 is None else P38[s].astype(np.float32), u=u.astype(np.float16), pose=np.moveaxis(P_[s], 1, 0).astype(np.float32), face=face[s], support=sup[s], speed=sp[s], angspeed=an[s]))
    return out, nefc


def plain_failure(pose):
    """pnp_task.failure from end poses (N, objects, 7): a neighbour tilted >= TOPPLE_DEG and not off the table, a neighbour
    off the table (z < TABLE_Z - 0.02), or the object off the table -> (N,) bool"""
    import pnp_task as P
    q = pose[..., 3:].astype(np.float64); q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1))); off = pose[..., 2] < P.TABLE_Z - 0.02
    return ((tilt[:, 1:] >= P.TOPPLE_DEG) & ~off[:, 1:]).any(1) | off[:, 1:].any(1) | off[:, 0]


def write(out_dir, st, res):
    """res: u (K, N, objects) + the resting state at the end of every branch (branch 0 = hold, 1.. = the chunks), see state_fields.py:
    face, support int8 and speed, angspeed float16, each (1 + K, N, objects)"""
    import pnp_chunk as C
    import pnp_undo as U
    u = res["u"]; moved = u.astype(np.float32) > U.TOL
    out = out_dir / C.label_file(st["key"]).name; tmp = out.with_suffix(".tmp.npz"); extra = {} if st.get("moves") is None else {"moves": st["moves"]}
    if st["replan"]:                               # chunk stays the RECORDED chunk; chunks = each copy's re-planned (unshifted) one
        extra.update(chunks=st["chunks"].astype(np.float32), seeds=st["seeds"].astype(np.int64), snippet=st["js"].astype(np.int64), error_model="replan")
    if res.get("plain_pose") is not None:          # move 0, chunk + 30-command hold, no undo: end poses (N, objects, 7) and pnp_task.failure per copy
        extra.update(plain_pose=res["plain_pose"], plain_fail=plain_failure(res["plain_pose"]))
    np.savez(tmp, **extra, d=st["d"], c=moved.sum(1).astype(int), g=st["plan"][0], chunk=st["plan"][1:1 + st["chunks"].shape[1]], phase=st["phase"], fail0=st["fail0"], moved=moved, u=u, held=st["held"], copies=moved.shape[1],
             face=res["face"], support=res["support"], speed=res["speed"], angspeed=res["angspeed"], pose=res["pose"])
    tmp.replace(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("keys"); ap.add_argument("--wide", action="store_true"); ap.add_argument("--out")
    ap.add_argument("--worlds", type=int, default=4096); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--copies", type=int)
    ap.add_argument("--tag", help="runs/<tag> to read the states from (default play); other tags use their own rng stream; keys 'all' = every decision of the tag")
    ap.add_argument("--error-model", choices=("shift", "replan"), default="shift", help="shift: recorded chunk, objects moved by the perception draw (pnp_chunk); "
                    "replan: world as recorded, the driver re-plans the chunk from the perception draw (pnp_wm.truth_job); needs --out")
    ap.add_argument("--move-len", type=int, default=8, help="commands per move (2 = one world-model step, as the Jenga filter's action); undo and hold follow")
    ap.add_argument("--random-moves", type=int, default=0, help="moves 1..R = random chunks (8 steps <= 1 cm per axis from the start target, gripper held) instead of shifts")
    ap.add_argument("--plain", action="store_true", help="one more branch per copy: move 0 + 30-command hold without the undo -> plain_pose, plain_fail")
    a = ap.parse_args(); t0 = time.time()
    import multiprocessing as mp
    import keys as KY
    import warp_sim as WS
    xmls = WS.scene_xmls(); _init(a.wide, xmls, a.copies, a.tag, a.error_model, a.plain, a.random_moves, a.move_len)
    import pnp_chunk as C
    import pnp_task as P
    import pnp_undo as U
    import pnp_wm as W
    assert a.out or (a.tag in (None, "play") and a.error_model == "shift" and not a.plain), "--tag / --error-model replan / --plain need --out"
    out_dir = Path(a.out) if a.out else W.V1 / ("labels_chunk_warp_wide" if a.wide else "labels_chunk_warp")
    assert out_dir.resolve().name not in FORBIDDEN, f"refusing to write into {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = tag_keys(a.tag) if a.tag not in (None, "play") and a.keys == "all" else KY.parse(a.keys); todo = [k for k in keys if a.overwrite or not (out_dir / C.label_file(k).name).exists()]
    K = 1 + (a.random_moves if a.random_moves else 5 if a.wide else C.K_SHIFT); n_state = U.N * (1 + K + int(a.plain)); per_batch = a.worlds // n_state; nworld = per_batch * n_state
    print(f"{len(keys)} keys, {len(todo)} to do; error model {a.error_model}{' + plain branch' if a.plain else ''}, {'wide' if a.wide else 'default'} shifts, K = {K} chunks x {U.N} copies -> {n_state} worlds per state, "
          f"{per_batch} states ({nworld} worlds) per batch -> {out_dir}", flush=True)
    stats = dict(states=0, batches=0, t_gpu=0.0, t_wait_prep=0.0, t_write=0.0, t_setup=0.0, max_nefc=0, per_layout={})
    todo.sort(key=lambda k: (k[1], k[0], k[2]))
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.wide, xmls, a.copies, a.tag, a.error_model, a.plain, a.random_moves, a.move_len)) as pool:
        it = pool.imap(prep, todo, chunksize=8); pos = 0
        for config in P.CONFIGS:
            n_c = sum(k[1] == config for k in todo)
            if not n_c:
                continue
            t = time.time(); sim = WS.WarpPnp(config, xmls[config], nworld); sim.warm(); sim.wp.synchronize(); ts = time.time() - t; stats["t_setup"] += ts
            tc = time.time(); done_c = 0
            while done_c < n_c:
                t = time.time(); states = [next(it) for _ in range(min(per_batch, n_c - done_c))]; stats["t_wait_prep"] += time.time() - t
                t = time.time(); moved, nefc = run_batch(sim, states); stats["t_gpu"] += time.time() - t
                t = time.time()
                for st, mv in zip(states, moved):
                    write(out_dir, st, mv)
                stats["t_write"] += time.time() - t; done_c += len(states); stats["states"] += len(states); stats["batches"] += 1
                stats["max_nefc"] = max(stats["max_nefc"], nefc)
                print(f"  {config}: {done_c}/{n_c} states, total {stats['states']}/{len(todo)}, wall {time.time() - t0:.0f} s, max nefc {nefc}/{sim.njmax}", flush=True)
            stats["per_layout"][config] = dict(states=n_c, setup_s=round(ts, 1), run_s=round(time.time() - tc, 1))
            mem = sim.wp.get_mempool_used_mem_high("cuda:0") / 2 ** 30
            sim.graph = None; del sim; gc.collect()
    stats.update(wall_s=round(time.time() - t0, 1), gpu_mem_pool_high_GB=round(mem, 2) if stats["states"] else 0.0, worlds=nworld, procs=a.procs, wide=a.wide,
                 njmax=WS.NJMAX, nconmax=WS.NCONMAX)
    for k in ("t_gpu", "t_wait_prep", "t_write", "t_setup"):
        stats[k] = round(stats[k], 1)
    print("STATS", json.dumps(stats), flush=True)
    (out_dir / "_run_stats.jsonl").open("a").write(json.dumps(dict(keys=a.keys, **stats)) + "\n")


if __name__ == "__main__":
    main()
