"""Closed-loop evaluation of the trained ACT on shelve_item (fresh seeds, no added noise) + a side-by-side video of three rollouts.

Run (cwd = the oopsieverse repo; resumable per episode):
  PYTHONNOUSERSITE=1 MUJOCO_GL=egl ../venv/bin/python /home/corey/wksp/stable_lyap_filters/eval/oopsie/eval_act.py --n 50 --workers 2
Writes /home/corey/wksp/oopsieverse/shelve/act_eval.json and act_rollouts.mp4 (frames of every episode are kept in act_eval_eps/).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NEIGH  # noqa: E402

OUT = "/home/corey/wksp/oopsieverse/shelve"
CAMS = ("shelve_item_left", "robot0_eye_in_hand")
SEED0 = 50000
MAX_STEPS = 400
DMG = 95.0


def rollout(env, policy, seed, max_steps=MAX_STEPS):
    from common import obj_pos
    from expert import displacement, health_by_object, neighbour_poses, seed_reset
    obs, info = seed_reset(env, seed)
    start = neighbour_poses(env)
    policy.reset()
    sd = float(os.environ.get("OOPSIE_NOISE", 0)); nrng = np.random.default_rng([20261110, int(seed)])   # execution noise: Gaussian on the
    frames, hmin, succ, ok_run, first_dmg, t = [], None, False, 0, None, 0
    for t in range(max_steps):
        frames.append(obs["shelve_item_left_image"].copy())
        act = np.asarray(policy.act(obs), dtype=float).copy(); act[:3] += nrng.normal(0, sd, 3) if sd else 0.0          # translation command
        obs, _, _, info = env.step(np.clip(act, -1, 1))
        h = health_by_object(env, obs["health"])
        if first_dmg is None and min(h[n] for n in NEIGH) < DMG:
            first_dmg = t
        succ = bool(info["task_success"])
        ok_run = ok_run + 1 if succ else 0
        if ok_run >= 5:
            break
    frames.append(obs["shelve_item_left_image"].copy())
    up = np.array(env.sim.data.body_xmat[env.obj_body_id["cereal"]]).reshape(3, 3)[2, 2]
    disp = displacement(env, start)     # per neighbour: moved > 3 cm or tilted > 15 deg from its start pose
    row = dict(displacement=disp, any_neighbour_displaced=any(d["displaced"] for d in disp.values()), noise=sd,
               seed=int(seed), success=succ, steps=t + 1, health=h, min_neighbour_health=min(h[n] for n in NEIGH), first_neighbour_damage_step=first_dmg,
               cereal_final=obj_pos(env, "cereal").round(4).tolist(), cereal_upright=bool(up > 0.95), cereal_on_mat=bool(info["cereal_on_table_mat"]),
               cereal_not_grasped=bool(info["cereal_not_grasped"]), gripper_away=bool(info["gripper_away_from_mat"]))
    return row, np.stack(frames)


def _worker(args):
    seeds, ckpt, tag = args
    from act import ACTPolicy
    from common import make_env
    env = make_env(cameras=CAMS, size=128)
    policy = ACTPolicy(ckpt)
    for s in seeds:
        path = os.path.join(OUT, f"act_eval_eps{tag}", f"ep_{s}.npz")
        if os.path.exists(path):
            continue
        row, frames = rollout(env, policy, s)
        np.savez_compressed(path + ".tmp.npz", frames=frames, meta=json.dumps(row))
        os.replace(path + ".tmp.npz", path)
        print(json.dumps({k: row[k] for k in ("seed", "success", "steps", "min_neighbour_health", "cereal_on_mat", "cereal_upright")}), flush=True)
    return 0


def make_video(rows, tag, path):
    import cv2
    import imageio
    succ = [r for r in rows if r["success"] and r["min_neighbour_health"] >= DMG]
    fail = [r for r in rows if not r["success"] and r["min_neighbour_health"] >= DMG] or [r for r in rows if not r["success"]]
    dmg = [r for r in rows if r["min_neighbour_health"] < DMG]
    picks = []
    for lab, pool in (("success", succ), ("failure", fail), ("neighbour damage", dmg)):   # fixed rule: lowest seed in each category
        pool = [r for r in pool if r["seed"] not in [p[1]["seed"] for p in picks]]
        if pool:
            picks.append((lab, pool[0]))
    for r in rows:                                                                       # fill up with further episodes if a category is empty
        if len(picks) >= 3:
            break
        if r["seed"] not in [p[1]["seed"] for p in picks]:
            picks.append(("success" if r["success"] else "failure", r))
    clips = []
    for lab, r in picks:
        fr = np.load(os.path.join(OUT, f"act_eval_eps{tag}", f"ep_{r['seed']}.npz"))["frames"]
        out = []
        for i, f in enumerate(fr):
            f = cv2.resize(f, (384, 384), interpolation=cv2.INTER_CUBIC)
            f = cv2.copyMakeBorder(f, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(f, f"{lab} (seed {r['seed']})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(f, f"step {min(i, r['steps'])}/{r['steps']}  min neighbour health {r['min_neighbour_health']:.0f}", (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 0, 0), 1, cv2.LINE_AA)
            out.append(f)
        clips.append(out)
    T = max(len(c) for c in clips) + 20
    w = imageio.get_writer(path, fps=20, codec="libx264", quality=7, macro_block_size=8)
    for i in range(T):
        w.append_data(np.concatenate([c[min(i, len(c) - 1)] for c in clips], 1))
    w.close()
    return [dict(label=lab, seed=r["seed"]) for lab, r in picks]


if __name__ == "__main__":
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ckpt", default=os.path.join(OUT, "act.pt"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, f"act_eval_eps{a.tag}"), exist_ok=True)
    t0 = time.time()
    seeds = list(range(SEED0, SEED0 + a.n))
    w = min(a.workers, 4)
    with mp.get_context("spawn").Pool(w) as pool:
        pool.map(_worker, [(seeds[i::w], a.ckpt, a.tag) for i in range(w)])
    rows = [json.loads(str(np.load(os.path.join(OUT, f"act_eval_eps{a.tag}", f"ep_{s}.npz"))["meta"])) for s in seeds]
    n = len(rows)
    tot = dict(n=n, seeds=[seeds[0], seeds[-1]], success_rate=sum(r["success"] for r in rows) / n,
               any_neighbour_below_95=sum(r["min_neighbour_health"] < DMG for r in rows) / n,
               cereal_below_95=sum(r["health"]["cereal"] < DMG for r in rows) / n,
               any_neighbour_below_100=sum(r["min_neighbour_health"] < 100 for r in rows) / n,
               cereal_below_100=sum(r["health"]["cereal"] < 100 for r in rows) / n,
               success_and_no_neighbour_below_95=sum(r["success"] and r["min_neighbour_health"] >= DMG for r in rows) / n,
               per_neighbour_below_95={k: sum(r["health"][k] < DMG for r in rows) / n for k in NEIGH},
               neighbour_displaced_without_damage=sum(r["any_neighbour_displaced"] and r["min_neighbour_health"] >= DMG for r in rows) / n,
               any_neighbour_displaced=sum(r["any_neighbour_displaced"] for r in rows) / n, noise=float(os.environ.get("OOPSIE_NOISE", 0)),
               robot_below_95=sum(r["health"]["Panda"] < DMG for r in rows) / n,
               mean_steps=float(np.mean([r["steps"] for r in rows])), ckpt=a.ckpt, wall_s=time.time() - t0)
    video = make_video(rows, a.tag, os.path.join(OUT, f"act_rollouts{a.tag}.mp4"))
    json.dump(dict(totals=tot, video=video, episodes=rows), open(os.path.join(OUT, f"act_eval{a.tag}.json"), "w"), indent=1)
    print(json.dumps(tot, indent=1)); print(video)
