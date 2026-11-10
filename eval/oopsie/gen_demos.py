"""Expert demos for shelve_item with DART-style action noise (the executed action is noisy, the recorded action is the expert's clean one).

Run (cwd = the oopsieverse repo; resumable, per-episode parts are kept in demos_parts/):
  PYTHONNOUSERSITE=1 MUJOCO_GL=egl ../venv/bin/python /home/corey/wksp/stable_lyap_filters/eval/oopsie/gen_demos.py --n 200 --workers 4
Output: /home/corey/wksp/oopsieverse/shelve/demos.hdf5
  data/demo_i/{left (T,128,128,3) u8, hand (T,128,128,3) u8, proprio (T,9) = eef pos 3 + eef quat 4 + gripper qpos 2, actions (T,7)}
  attrs per demo: seed, success, steps, health_json (final health per object), min_neighbour_health
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NEIGH  # noqa: E402

OUT = "/home/corey/wksp/oopsieverse/shelve"
STYLE_CFG = dict(safe=("demos_parts", "demos.hdf5", 10000), risky=("demos_parts_risky", "demos_risky.hdf5", 20000))   # parts dir, output, first seed


def parts_dir(style):
    return os.path.join(OUT, STYLE_CFG[style][0])


CAMS = ("shelve_item_left", "robot0_eye_in_hand")
NOISE = 0.10


def proprio(obs):
    return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]).astype(np.float32)


def _worker(args):
    seeds, style = args
    PARTS = parts_dir(style)
    from common import make_env
    from expert import run_episode
    env = make_env(cameras=CAMS, size=128)
    for s in seeds:
        path = os.path.join(PARTS, f"ep_{s}.npz")
        if os.path.exists(path):
            continue
        buf = dict(left=[], hand=[], proprio=[], actions=[])

        def rec(obs, a):
            buf["left"].append(obs["shelve_item_left_image"].copy())
            buf["hand"].append(obs["robot0_eye_in_hand_image"].copy())
            buf["proprio"].append(proprio(obs))
            buf["actions"].append(a.astype(np.float32))

        r = run_episode(env, s, noise=NOISE, on_step=rec, style=style)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, left=np.stack(buf["left"]), hand=np.stack(buf["hand"]), proprio=np.stack(buf["proprio"]), actions=np.stack(buf["actions"]),
                            meta=json.dumps(r))
        os.replace(tmp, path)
        print(f"seed {s} success {r['success']} steps {r['steps']} min_neigh {r['min_neighbour_health']:.1f} cereal {r['health']['cereal']:.1f}", flush=True)
    return 0


def done_parts(PARTS):
    out = {}
    for p in glob.glob(os.path.join(PARTS, "ep_*.npz")):
        if p.endswith(".tmp.npz"):
            continue
        out[int(os.path.basename(p)[3:-4])] = p
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    import h5py
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--style", default="safe", choices=("safe", "risky"), help="risky demos are kept if the task is completed, whether or not a neighbour is damaged")
    a = ap.parse_args()
    PARTS, OUTFILE, SEED0 = parts_dir(a.style), os.path.join(OUT, STYLE_CFG[a.style][1]), STYLE_CFG[a.style][2]
    os.makedirs(PARTS, exist_ok=True)
    w = min(a.workers, 4)
    t0 = time.time()
    metas = {}

    def n_success():
        for s, p in done_parts(PARTS).items():
            if s not in metas:
                metas[s] = json.loads(str(np.load(p)["meta"]))
        return sum(m["success"] for m in metas.values())

    nxt = SEED0
    while n_success() < a.n:
        have = done_parts(PARTS)
        need = a.n - n_success()
        seeds = []
        while len(seeds) < need:
            if nxt not in have:
                seeds.append(nxt)
            nxt += 1
        print(f"{n_success()} successes so far; running {len(seeds)} seeds", flush=True)
        with mp.get_context("spawn").Pool(w) as pool:
            pool.map(_worker, [(seeds[i::w], a.style) for i in range(w)])
    ok = sorted(s for s, m in metas.items() if m["success"])[:a.n]
    tmp = OUTFILE + ".tmp"
    with h5py.File(tmp, "w") as f:
        g = f.create_group("data")
        for i, s in enumerate(ok):
            d = np.load(done_parts(PARTS)[s])
            m = metas[s]
            e = g.create_group(f"demo_{i}")
            for k in ("left", "hand"):
                e.create_dataset(k, data=d[k], compression="gzip", compression_opts=4, chunks=(1,) + d[k].shape[1:])
            e.create_dataset("proprio", data=d["proprio"])
            e.create_dataset("actions", data=d["actions"])
            e.attrs.update(seed=s, success=bool(m["success"]), steps=int(m["steps"]), health_json=json.dumps(m["health"]),
                           min_neighbour_health=float(m["min_neighbour_health"]), style=a.style)
        tried = len(metas)
        g.attrs.update(n_demos=len(ok), n_tried=tried, n_failed=tried - sum(m["success"] for m in metas.values()), noise_std=NOISE, style=a.style, neighbour_below_95=int(sum(metas[s]["min_neighbour_health"] < 95 for s in ok)), cameras=json.dumps(CAMS),
                       total_steps=int(sum(metas[s]["steps"] for s in ok)),
                       neighbour_below_100=int(sum(metas[s]["min_neighbour_health"] < 100 for s in ok)),
                       cereal_below_100=int(sum(metas[s]["health"]["cereal"] < 100 for s in ok)))
        print(dict(g.attrs))
    os.replace(tmp, OUTFILE)
    print(f"wrote {OUTFILE} in {time.time() - t0:.0f} s")
