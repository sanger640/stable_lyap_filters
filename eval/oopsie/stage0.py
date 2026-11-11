"""Stage 0 rollouts for shelve_item (simulator side of results/oopsie/oopsie_protocol.json "stage0").

  S0a  200 episodes (seeds 60000-60199), act_mixed.pt, execution noise std 0.1 (rng [20261110, seed], as eval_act.py).
  S0b  fork check on 30 episodes (61000-61029): at every 25th control step from 25 until the box is released, snapshot simulator +
       DamageSim + controller + policy state and run 16 copies to the end with fresh noise (rng [20261110, seed, step, copy]).
       First 5 episodes: 16 more copies per snapshot with NO noise (they must be identical).
       Every S0b episode is also run once without any snapshot / restore; the forked trunk must end bit-identically to it.

Run (cwd = the oopsieverse repo; resumable per episode; at most 2 workers):
  PYTHONNOUSERSITE=1 MUJOCO_GL=egl ../venv/bin/python /home/corey/wksp/stable_lyap_filters/eval/oopsie/stage0.py --part s0b --workers 2
  ... --part s0a        ... --part selftest (one dev seed, not a registered one)
Outputs under /home/corey/wksp/oopsieverse/shelve/stage0/: s0a.json, s0b.json, s0b_control.json, s0b/ep_<seed>_t<step>.npz (frames + labels).
"""
import argparse
import copy
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NEIGH  # noqa: E402

OUT = "/home/corey/wksp/oopsieverse/shelve"
S0 = os.path.join(OUT, "stage0")
CKPT = os.path.join(OUT, "act_mixed.pt")
CAMS = ("shelve_item_left", "robot0_eye_in_hand")
NOISE, MAX_STEPS, DMG, EVERY, COPIES, BIG = 0.1, 400, 95.0, 25, 16, 384
S0A_SEEDS, S0B_SEEDS, N_CONTROL = range(60000, 60200), range(61000, 61030), 5
MIN_FREE_MB = 3000
OBSERVABLE_STATE = ("_time_since_last_sample", "_sampled", "_current_delay", "_current_observed_value")


def wait_for_gpu(first):
    """Do not add load when the GPU is nearly full (another job's pools). Before the env exists we need room; afterwards only pause."""
    t_wait = time.time()
    while True:
        try:
            free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
        except Exception:
            return
        if free >= MIN_FREE_MB or (not first and free >= 1000 and time.time() - t_wait > 3600):
            return
        print(f"GPU free {free} MiB: waiting", flush=True)
        time.sleep(60)


# ── exact snapshot / restore ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _keep(v):
    n = type(v).__name__
    if isinstance(v, (np.ndarray, np.generic, int, float, bool, type(None))) or n in ("DeltaBuffer", "RingBuffer"):
        return True
    return isinstance(v, dict) and len(v) > 0 and all(isinstance(x, np.ndarray) or type(x).__name__ in ("DeltaBuffer", "RingBuffer") for x in v.values())


def _stateful(env):
    r = env.robots[0]
    cc = r.composite_controller
    return [r, cc] + list(cc.part_controllers.values()) + list(r.gripper.values())


class Snapshot:
    """Everything needed to resume an episode exactly: MuJoCo integration state (qpos, qvel, act, time, ctrl, warm start, ...),
    numeric state of the robot / composite controller / OSC / gripper objects (goal pose, gripper command, buffers), env step counters,
    DamageSim health and the evaluators' previous velocities."""

    def __init__(self, env):
        import mujoco
        m, d = env.sim.model._model, env.sim.data._data
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.mj = np.empty(mujoco.mj_stateSize(m, self.spec))
        mujoco.mj_getState(m, d, self.mj, self.spec)
        self.objs = [{k: copy.deepcopy(v) for k, v in o.__dict__.items() if k not in ("link_healths", "damage_info") and _keep(v)} for o in _stateful(env)]
        self.env = {k: copy.deepcopy(getattr(env, k)) for k in ("timestep", "cur_time", "done") if hasattr(env, k)}
        # robosuite Observables keep their own sampling clock and last value; without these a restored copy inherits the previous copy's
        # clock and the camera observation can be stale or garbled (found with the zero-noise control on a dev seed)
        self.obsv = {n: {k: copy.deepcopy(getattr(o, k)) for k in OBSERVABLE_STATE} for n, o in env._observables.items()}
        self.obs_cache = copy.deepcopy(env._obs_cache)
        self.dmg = [(dict(o.link_healths), copy.deepcopy(o.damage_info),
                     [(copy.deepcopy(e.prev_linear_velocities), e._tracking_initialized) for e in o.damage_evaluators if hasattr(e, "prev_linear_velocities")])
                    for o in env.get_damageable_objects()]

    def restore(self, env):
        import mujoco
        m, d = env.sim.model._model, env.sim.data._data
        mujoco.mj_setState(m, d, self.mj, self.spec)
        env.sim.forward()                                          # derived quantities for the restored state
        mujoco.mj_setState(m, d, self.mj, self.spec)               # mj_forward overwrote the solver warm start: put the saved one back
        for o, st in zip(_stateful(env), self.objs):
            for k, v in st.items():
                setattr(o, k, copy.deepcopy(v))
        for k, v in self.env.items():
            setattr(env, k, copy.deepcopy(v))
        for n, st in self.obsv.items():
            for k, v in st.items():
                setattr(env._observables[n], k, copy.deepcopy(v))
        env._obs_cache = copy.deepcopy(self.obs_cache)
        for o, (lh, di, evs) in zip(env.get_damageable_objects(), self.dmg):
            o.link_healths.clear(); o.link_healths.update(lh)
            o.damage_info = copy.deepcopy(di)
            for e, (pv, ti) in zip([e for e in o.damage_evaluators if hasattr(e, "prev_linear_velocities")], evs):
                e.prev_linear_velocities.clear(); e.prev_linear_velocities.update(copy.deepcopy(pv))
                e._tracking_initialized = ti
                for name in ("impact_forces", "unfiltered_raw_sim_forces", "filtered_raw_sim_forces", "unfiltered_qs_forces", "filtered_qs_forces",
                             "contacts_by_part", "damage_potentials"):
                    getattr(e, name).clear()        # per-step logs only (they grow without bound otherwise); not read by the damage rule


# ── episode pieces ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Runner:
    def __init__(self):
        from act import ACTPolicy
        from common import make_env
        wait_for_gpu(True)
        self.env = make_env(cameras=CAMS, size=128)
        if os.environ.get("STAGE0_NO_SEG", "1") == "1":
            self.env.render_segmentation = False                   # the segmentation observations are unused; skipping them only saves renders
        self.policy = ACTPolicy(CKPT)
        self.flip = None

    def big_frame(self, obs):
        """384 px frame of the fixed camera, upright like the 128 px observation image (orientation checked once against it)."""
        import cv2
        f = np.asarray(self.env.sim.render(camera_name="shelve_item_left", width=BIG, height=BIG))
        ref = obs["shelve_item_left_image"].astype(float)
        if self.flip is None:
            e = [np.abs(cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA).astype(float) - ref).mean() for x in (f, f[::-1])]
            self.flip = bool(e[1] < e[0])
            print(f"384 px render vs obs: mean abs error as-is {e[0]:.1f}, flipped {e[1]:.1f} -> flip={self.flip}", flush=True)
            assert min(e) < 12 and max(e) > 2 * min(e), "cannot match the 384 px render to the observation image"
        f = np.ascontiguousarray(f[::-1] if self.flip else f).astype(np.uint8)
        err = np.abs(cv2.resize(f, (128, 128), interpolation=cv2.INTER_AREA).astype(float) - ref).mean()
        assert err < 12, f"observation image does not match a fresh render of the same state (mean abs error {err:.1f}): rendering is broken"
        return f

    def start(self, seed):
        from expert import neighbour_poses, seed_reset
        import gc
        # robosuite bug worked around here: a hard reset builds a new simulator + GL context, and the OLD render context is only freed
        # when Python's cyclic GC gets to it. Its __del__ then calls mjr_freeContext while the NEW GL context is bound, which deletes the
        # new context's framebuffers / textures by id; from that step on every camera observation is stale or garbled (seen as: hand
        # image = left view, left image = segmentation stripes), at a GC-timed, history-dependent step. So: free the old MuJoCo render
        # context explicitly while its own GL context is bound (the later __del__ is then a no-op), collect right after the reset,
        # re-bind the live context, and keep the cyclic GC off until the next reset.
        gc.enable()
        old = getattr(self.env.sim, "_render_context_offscreen", None) if getattr(self.env, "sim", None) is not None else None
        if old is not None:
            old.gl_ctx.make_current()
            old.con.free()
        del old
        obs, _ = seed_reset(self.env, seed)
        gc.collect()
        self.env.sim._render_context_offscreen.gl_ctx.make_current()
        gc.disable()
        self.big_frame(obs)                                        # asserts that the observation image matches a fresh render
        self.policy.reset()
        self.start_poses = neighbour_poses(self.env)
        return obs

    def grasped_at(self, snap):
        """Grasp flag at a snapshot (restores it first; the caller restores again anyway)."""
        snap.restore(self.env)
        return self.grasped()

    def grasped(self):
        import robocasa.utils.object_utils as OU
        return bool(OU.check_obj_grasped(self.env, "cereal"))

    def run(self, obs, t0, ok_run, rng, on_decision=None, was_grasped=False, released=False, debounce=0):
        """Run from control step t0 to the episode end (eval_act.py's rule: 5 consecutive success steps or MAX_STEPS in total).
        rng None = no noise. on_decision(t, obs, ok_run, rng, was_grasped) is called before acting at every EVERY-th step until release;
        it must leave the env / policy exactly as it found them.
        Release rule: debounce = 0 is the literal S0b rule (the first step at which check_obj_grasped is false after having been true).
        That flag flickers while the fingers close, which ended the decisions at step 50 in 10 of the 30 S0b episodes. debounce = n
        (used by the do-undo rollouts) calls the box released only after n consecutive not-grasped steps; self.literal_released then records
        whether the literal rule would already have stopped."""
        from common import obj_pos
        from expert import displacement, health_by_object
        env, policy = self.env, self.policy
        succ, t, info, h = False, t0 - 1, None, None
        lost, self.literal_released = 0, False
        for t in range(t0, MAX_STEPS):
            if on_decision is not None and not released and t >= EVERY and t % EVERY == 0:
                on_decision(t, obs, ok_run, rng, was_grasped)
            a = np.asarray(policy.act(obs), dtype=float).copy()
            if rng is not None:
                a[:3] += rng.normal(0, NOISE, 3)
            obs, _, _, info = env.step(np.clip(a, -1, 1))
            g = self.grasped()
            if debounce:
                self.literal_released = self.literal_released or (was_grasped and not g)
                lost = lost + 1 if (was_grasped and not g) else 0
                released = released or lost >= debounce
            else:
                released = released or (was_grasped and not g)
            was_grasped = was_grasped or g
            succ = bool(info["task_success"])
            ok_run = ok_run + 1 if succ else 0
            if ok_run >= 5:
                break
        h = health_by_object(env, obs["health"])
        disp = displacement(env, self.start_poses)
        row = dict(success=succ, steps=t + 1, health=h, min_neighbour_health=min(h[n] for n in NEIGH),
                   any_neighbour_below_95=bool(min(h[n] for n in NEIGH) < DMG), displacement=disp,
                   any_neighbour_displaced=any(d["displaced"] for d in disp.values()), cereal_final=[float(x) for x in obj_pos(env, "cereal")],
                   cereal_upright=bool(np.array(env.sim.data.body_xmat[env.obj_body_id["cereal"]]).reshape(3, 3)[2, 2] > 0.95),
                   released=bool(released))
        return row, obs


def s0a_episode(R, seed):
    obs = R.start(seed)
    row, _ = R.run(obs, 0, 0, np.random.default_rng([20261110, int(seed)]))
    return dict(seed=int(seed), noise=NOISE, **row)


def same(a, b):
    """Bit-identical outcome of two runs (exact final cereal position, health, steps)."""
    return a["cereal_final"] == b["cereal_final"] and a["health"] == b["health"] and a["steps"] == b["steps"] and a["success"] == b["success"]


def s0b_episode(R, seed, control, out_dir, copies=COPIES):
    seed = int(seed)
    # reference: the same episode with no snapshot / restore at all
    obs = R.start(seed)
    ref, _ = R.run(obs, 0, 0, np.random.default_rng([20261110, seed]))
    decisions, ctrl = [], []

    def on_decision(t, obs, ok_run, rng, was_grasped):
        snap = Snapshot(R.env)
        pol = (R.policy.t, list(R.policy.preds))
        obs0 = {k: np.array(v, copy=True) for k, v in obs.items() if isinstance(v, np.ndarray)}
        dec_frame = R.big_frame(obs)

        def fork(noise_rng):
            snap.restore(R.env)
            R.policy.t, R.policy.preds = pol[0], list(pol[1])
            row, o = R.run({k: v.copy() for k, v in obs0.items()}, t, ok_run, noise_rng, was_grasped=was_grasped)
            return row, o

        rows, frames = [], []
        for c in range(copies):
            row, o = fork(np.random.default_rng([20261110, seed, int(t), c]))
            rows.append(row); frames.append(R.big_frame(o))
        nd, ns = sum(r["any_neighbour_below_95"] for r in rows), sum(r["any_neighbour_displaced"] for r in rows)
        np.savez_compressed(os.path.join(out_dir, f"ep_{seed}_t{t:03d}.npz"), decision_frame=dec_frame, end_frames=np.stack(frames),
                            damage=np.array([r["any_neighbour_below_95"] for r in rows]), displaced=np.array([r["any_neighbour_displaced"] for r in rows]),
                            success=np.array([r["success"] for r in rows]), steps=np.array([r["steps"] for r in rows]),
                            health=np.array([[r["health"][n] for n in NEIGH] for r in rows], dtype=np.float32),
                            dpos=np.array([[r["displacement"][n]["dpos"] for n in NEIGH] for r in rows], dtype=np.float32),
                            tilt=np.array([[r["displacement"][n]["tilt"] for n in NEIGH] for r in rows], dtype=np.float32),
                            cereal_health=np.array([r["health"]["cereal"] for r in rows], dtype=np.float32),
                            cereal_final=np.array([r["cereal_final"] for r in rows]), neighbours=np.array(NEIGH), seed=seed, step=int(t))
        decisions.append(dict(seed=seed, step=int(t), n_copies=copies, n_damage=int(nd), n_displaced=int(ns), n_success=int(sum(r["success"] for r in rows)),
                              fork_damage=bool(2 <= nd <= copies - 2), fork_displaced=bool(2 <= ns <= copies - 2),
                              n_damage_not_displaced=int(sum(r["any_neighbour_below_95"] and not r["any_neighbour_displaced"] for r in rows)),
                              n_displaced_not_damage=int(sum(r["any_neighbour_displaced"] and not r["any_neighbour_below_95"] for r in rows)),
                              was_grasped=bool(was_grasped)))
        if control:
            crow = [fork(None)[0] for _ in range(copies)]
            ctrl.append(dict(seed=seed, step=int(t), n_copies=copies, all_identical=bool(all(same(crow[0], r) for r in crow)),
                             n_distinct_cereal_final=len({tuple(r["cereal_final"]) for r in crow}),
                             n_damage=int(sum(r["any_neighbour_below_95"] for r in crow)), n_displaced=int(sum(r["any_neighbour_displaced"] for r in crow)),
                             n_success=int(sum(r["success"] for r in crow)), cereal_final=crow[0]["cereal_final"]))
        snap.restore(R.env)                                        # hand the trunk back exactly as it was
        R.policy.t, R.policy.preds = pol[0], list(pol[1])

    obs = R.start(seed)
    trunk, _ = R.run(obs, 0, 0, np.random.default_rng([20261110, seed]), on_decision=on_decision)
    for d in decisions:
        d.update(trunk_damage=trunk["any_neighbour_below_95"], trunk_displaced=trunk["any_neighbour_displaced"], trunk_success=trunk["success"])
    return dict(seed=seed, trunk=trunk, unforked=ref, trunk_matches_unforked=same(trunk, ref), decisions=decisions, control=ctrl)


# ── amendment 1: do-undo rollouts (S0c-undo) ─────────────────────────────────────────────────────────────────────────────────────
UNDO_SEEDS, UNDO_H, UNDO_SETTLE = range(62000, 62030), 32, 10
RELEASE_DEBOUNCE = 10   # do-undo decisions stop once the box has been not-grasped for 10 consecutive steps (see Runner.run)
GRIP_HOLD = 0.0     # the Panda gripper command is rate-like (the opening target moves by sign(command) each step): 0 keeps the current opening


# ── amendment 2: do-undo with the arm servoed back to its recorded pose (S0c-undo2) ──────────────────────────────────────────────
UNDO2_SEEDS, UNDO2_SERVO = range(63000, 63030), 42
SERVO_KP = 1.0      # command = clip(SERVO_KP * pose error in controller units (0.05 m, 0.5 rad per unit command), -1, 1); see the report for the dev-seed tuning


def eef_pose(env):
    sid = env.robots[0].eef_site_id["right"]
    return np.array(env.sim.data.site_xpos[sid]), np.array(env.sim.data.site_xmat[sid]).reshape(3, 3).copy()


def servo_command(env, pos0, R0, kp):
    """Proportional pose command towards (pos0, R0): world-frame error -> base frame (world rotated 180 deg about z) -> controller units."""
    from scipy.spatial.transform import Rotation
    p, Rm = eef_pose(env)
    ep = (pos0 - p) / 0.05
    er = Rotation.from_matrix(R0 @ Rm.T).as_rotvec() / 0.5
    return np.clip(kp * np.array([-ep[0], -ep[1], ep[2], -er[0], -er[1], er[2]]), -1, 1)


def undo_episode(R, seed, out_dir, copies=COPIES, servo_kp=None, trace=None):
    """At each decision, from one snapshot: `copies` do-undo copies (policy closed loop for UNDO_H steps with a fresh noise stream, the
    executed commands undone in reverse order with the gripper held, UNDO_SETTLE zero-command steps) and `copies` hold copies (zero
    command, gripper held, 2 * UNDO_H + UNDO_SETTLE steps, same noise streams). Noise is added to every executed command.
    servo_kp given (amendment 2): the undo is instead UNDO2_SERVO steps of proportional servo back to the end-effector pose recorded at
    the decision (gripper held, noise added); the copy has the same total length. trace: optional list collecting per-step position
    errors of the servo phase (dev tuning only)."""
    from scipy.spatial.transform import Rotation
    from common import eef
    from expert import displacement, health_by_object, neighbour_poses
    seed = int(seed)
    env, decisions = R.env, []
    total = 2 * UNDO_H + UNDO_SETTLE

    def on_decision(t, obs, ok_run, rng, was_grasped):
        literal = R.literal_released                               # True: the literal (flickering) S0b release rule would have stopped before this decision
        snap = Snapshot(env)
        pol = (R.policy.t, list(R.policy.preds))
        obs0 = {k: np.array(v, copy=True) for k, v in obs.items() if isinstance(v, np.ndarray)}
        dec_frame = R.big_frame(obs)
        poses0, h0, eef0 = neighbour_poses(env), health_by_object(env, obs["health"]), eef(env)
        pos0, R0 = eef_pose(env)

        def measure(o):
            h = health_by_object(env, o["health"])
            disp = displacement(env, poses0)
            return dict(displaced=any(d["displaced"] for d in disp.values()), damage=any(h[n] < DMG and h0[n] >= DMG for n in NEIGH),
                        dpos=[disp[n]["dpos"] for n in NEIGH], tilt=[disp[n]["tilt"] for n in NEIGH], health=[h[n] for n in NEIGH],
                        cereal_grasped=R.grasped(), eef_err=float(np.linalg.norm(eef(env) - eef0)),
                        ori_err=float(np.linalg.norm(Rotation.from_matrix(R0 @ eef_pose(env)[1].T).as_rotvec())), frame=R.big_frame(o))

        def step(cmd, nrng):
            cmd = np.asarray(cmd, dtype=float).copy()
            cmd[:3] += nrng.normal(0, NOISE, 3)
            cmd = np.clip(cmd, -1, 1)
            return env.step(cmd)[0], cmd

        und, hold = [], []
        for c in range(copies):
            snap.restore(env)
            R.policy.t, R.policy.preds = pol[0], list(pol[1])
            nrng = np.random.default_rng([20261110, seed, int(t), c])
            o, done = {k: v.copy() for k, v in obs0.items()}, []
            for _ in range(UNDO_H):                                 # do: the policy's next steps, closed loop
                o, cmd = step(R.policy.act(o), nrng)
                done.append(cmd)
            if servo_kp is not None:                                # undo (amendment 2): servo back to the recorded pose, gripper held
                tr = []
                for _ in range(UNDO2_SERVO):
                    tr.append(float(np.linalg.norm(eef(env) - eef0)))
                    o, _ = step(np.concatenate([servo_command(env, pos0, R0, servo_kp), [GRIP_HOLD]]), nrng)
                if trace is not None:
                    trace.append((int(t), c, tr + [float(np.linalg.norm(eef(env) - eef0))]))
            else:
                for cmd in reversed(done):                          # undo (amendment 1): negated pose deltas in reverse order, gripper held
                    o, _ = step(np.concatenate([-cmd[:6], [GRIP_HOLD]]), nrng)
                for _ in range(UNDO_SETTLE):
                    o, _ = step(np.concatenate([np.zeros(6), [GRIP_HOLD]]), nrng)
            und.append(measure(o))
            snap.restore(env)                                       # hold: same noise stream, zero command throughout
            nrng = np.random.default_rng([20261110, seed, int(t), c])
            o = None
            for _ in range(total):
                o, _ = step(np.concatenate([np.zeros(6), [GRIP_HOLD]]), nrng)
            hold.append(measure(o))
        arr = lambda rows, k, dt=None: np.array([r[k] for r in rows], dtype=dt)  # noqa: E731
        np.savez_compressed(os.path.join(out_dir, f"ep_{seed}_t{t:03d}.npz"), decision_frame=dec_frame,
                            undo_frames=arr(und, "frame"), hold_frames=arr(hold, "frame"),
                            displaced=arr(und, "displaced"), damage=arr(und, "damage"), dpos=arr(und, "dpos", np.float32), tilt=arr(und, "tilt", np.float32),
                            health=arr(und, "health", np.float32), cereal_grasped_at_end=arr(und, "cereal_grasped"), eef_return_error=arr(und, "eef_err"),
                            eef_return_ori_error=arr(und, "ori_err"), hold_eef_ori_drift=arr(hold, "ori_err"),
                            hold_displaced=arr(hold, "displaced"), hold_damage=arr(hold, "damage"), hold_dpos=arr(hold, "dpos", np.float32),
                            hold_tilt=arr(hold, "tilt", np.float32), hold_health=arr(hold, "health", np.float32),
                            hold_cereal_grasped_at_end=arr(hold, "cereal_grasped"), hold_eef_drift=arr(hold, "eef_err"),
                            health_at_decision=np.array([h0[n] for n in NEIGH], dtype=np.float32), cereal_grasped_at_decision=bool(R.grasped_at(snap)),
                            neighbours=np.array(NEIGH), seed=seed, step=int(t), gripper_hold_command=GRIP_HOLD, after_literal_release=bool(literal))
        decisions.append(dict(seed=seed, step=int(t), n_copies=copies, n_displaced=int(sum(r["displaced"] for r in und)), n_damage=int(sum(r["damage"] for r in und)),
                              n_displaced_hold=int(sum(r["displaced"] for r in hold)), n_damage_hold=int(sum(r["damage"] for r in hold)),
                              median_eef_return_error=float(np.median([r["eef_err"] for r in und])), eef_return_error=[r["eef_err"] for r in und],
                              median_eef_return_ori_error=float(np.median([r["ori_err"] for r in und])), eef_return_ori_error=[r["ori_err"] for r in und],
                              n_net_displaced=int(sum(u["displaced"] and not h["displaced"] for u, h in zip(und, hold))),
                              median_hold_eef_drift=float(np.median([r["eef_err"] for r in hold])),
                              n_cereal_grasped_at_end=int(sum(r["cereal_grasped"] for r in und)), was_grasped=bool(was_grasped),
                              after_literal_release=bool(literal)))
        snap.restore(env)
        R.policy.t, R.policy.preds = pol[0], list(pol[1])

    obs = R.start(seed)
    trunk, _ = R.run(obs, 0, 0, np.random.default_rng([20261110, seed]), on_decision=on_decision, debounce=RELEASE_DEBOUNCE)
    return dict(seed=seed, trunk=trunk, decisions=decisions)


def _worker(args):
    part, seeds = args
    R = Runner()
    d = os.path.join(S0, part + "_eps")
    os.makedirs(d, exist_ok=True)
    for sub in ("s0b", "undo", "undo2"):
        os.makedirs(os.path.join(S0, sub), exist_ok=True)
    for s in seeds:
        path = os.path.join(d, f"ep_{s}.json")
        if os.path.exists(path):
            continue
        wait_for_gpu(False)
        t0 = time.time()
        if part == "s0a":
            r = s0a_episode(R, s)
            print(f"s0a {s} success {r['success']} damage {r['any_neighbour_below_95']} displaced {r['any_neighbour_displaced']} steps {r['steps']} "
                  f"{time.time() - t0:.0f} s", flush=True)
        elif part in ("undo", "undo2"):
            r = undo_episode(R, s, out_dir=os.path.join(S0, part), servo_kp=SERVO_KP if part == "undo2" else None)
            print(f"{part} {s} decisions {[(x['step'], x['n_displaced'], x['n_damage'], x['n_displaced_hold'], round(x['median_eef_return_error'], 3)) for x in r['decisions']]} "
                  f"{time.time() - t0:.0f} s", flush=True)
        else:
            r = s0b_episode(R, s, control=s in list(S0B_SEEDS)[:N_CONTROL], out_dir=os.path.join(S0, "s0b"))
            print(f"s0b {s} trunk dmg {r['trunk']['any_neighbour_below_95']} match_unforked {r['trunk_matches_unforked']} "
                  f"decisions {[(x['step'], x['n_damage'], x['n_displaced']) for x in r['decisions']]} control {[c['all_identical'] for c in r['control']]} "
                  f"{time.time() - t0:.0f} s", flush=True)
        r["wall_s"] = time.time() - t0
        json.dump(r, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    return 0


def summarise(part):
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(S0, part + "_eps", "ep_*.json")))]
    n = len(rows)
    if part == "s0a":
        tot = dict(n=n, seeds=[S0A_SEEDS[0], S0A_SEEDS[-1]], policy=CKPT, noise=NOISE, success_rate=sum(r["success"] for r in rows) / n,
                   damage_rate=sum(r["any_neighbour_below_95"] for r in rows) / n,
                   displaced_rate=sum(r["any_neighbour_displaced"] for r in rows) / n,
                   displaced_without_damage_rate=sum(r["any_neighbour_displaced"] and not r["any_neighbour_below_95"] for r in rows) / n,
                   damage_without_displaced_rate=sum(r["any_neighbour_below_95"] and not r["any_neighbour_displaced"] for r in rows) / n,
                   per_neighbour_below_95={k: sum(r["health"][k] < DMG for r in rows) / n for k in NEIGH},
                   cereal_below_95=sum(r["health"]["cereal"] < DMG for r in rows) / n, mean_steps=float(np.mean([r["steps"] for r in rows])),
                   wall_s_sum=float(sum(r["wall_s"] for r in rows)))
        tot["pass"] = bool(0.05 <= tot["damage_rate"] <= 0.40 and tot["success_rate"] >= 0.60)
        json.dump(dict(totals=tot, episodes=rows), open(os.path.join(S0, "s0a.json"), "w"), indent=1)
        return tot
    if part in ("undo", "undo2"):
        dec = [d for r in rows for d in r["decisions"]]
        nd = len(dec)
        errs = np.array([e for d in dec for e in d["eef_return_error"]])
        oerr = np.array([e for d in dec for e in d.get("eef_return_ori_error", [np.nan])])
        steps = sorted({d["step"] for d in dec})
        sd = UNDO_SEEDS if part == "undo" else UNDO2_SEEDS
        tot = dict(n_episodes=n, seeds=[sd[0], sd[-1]], policy=CKPT, noise=NOISE, copies=COPIES, do_steps=UNDO_H,
                   undo="replay negated commands + %d settle steps" % UNDO_SETTLE if part == "undo" else "servo to the recorded pose for %d steps, Kp %.2f" % (UNDO2_SERVO, SERVO_KP),
                   eef_return_ori_error_median=float(np.nanmedian(oerr)), eef_return_ori_error_p90=float(np.nanpercentile(oerr, 90)),
                   eef_return_ori_error_max=float(np.nanmax(oerr)),
                   copies_net_displaced=sum(d.get("n_net_displaced", 0) for d in dec), decisions_any_net_displaced=sum(d.get("n_net_displaced", 0) > 0 for d in dec),
                   decisions_hold_displaced=sum(d["n_displaced_hold"] > 0 for d in dec), decisions_hold_displaced_share=sum(d["n_displaced_hold"] > 0 for d in dec) / max(nd, 1),
                   gripper_hold_command=GRIP_HOLD, n_decisions=nd, n_copies=nd * COPIES,
                   copies_displaced=sum(d["n_displaced"] for d in dec), copies_displaced_share=sum(d["n_displaced"] for d in dec) / max(nd * COPIES, 1),
                   copies_damage=sum(d["n_damage"] for d in dec), decisions_any_displaced=sum(d["n_displaced"] > 0 for d in dec),
                   decisions_any_displaced_share=sum(d["n_displaced"] > 0 for d in dec) / max(nd, 1),
                   n_decisions_literal_release_rule=sum(not d["after_literal_release"] for d in dec),
                   decisions_2_to_14_displaced=sum(2 <= d["n_displaced"] <= COPIES - 2 for d in dec), decisions_any_damage=sum(d["n_damage"] > 0 for d in dec),
                   hold_copies_displaced=sum(d["n_displaced_hold"] for d in dec), hold_copies_damage=sum(d["n_damage_hold"] for d in dec),
                   eef_return_error_median=float(np.median(errs)), eef_return_error_p90=float(np.percentile(errs, 90)), eef_return_error_max=float(errs.max()),
                   hold_eef_drift_median_of_medians=float(np.median([d["median_hold_eef_drift"] for d in dec])),
                   by_step={str(s): dict(decisions=sum(d["step"] == s for d in dec), decisions_any_displaced=sum(d["n_displaced"] > 0 for d in dec if d["step"] == s),
                                         copies_displaced=sum(d["n_displaced"] for d in dec if d["step"] == s),
                                         decisions_hold_displaced=sum(d["n_displaced_hold"] > 0 for d in dec if d["step"] == s),
                                         decisions_any_net_displaced=sum(d.get("n_net_displaced", 0) > 0 for d in dec if d["step"] == s),
                                         copies_damage=sum(d["n_damage"] for d in dec if d["step"] == s),
                                         median_eef_return_error=float(np.median([e for d in dec if d["step"] == s for e in d["eef_return_error"]])))
                            for s in steps}, wall_s_sum=float(sum(r["wall_s"] for r in rows)))
        json.dump(dict(totals=tot, decisions=[{k: v for k, v in d.items() if k not in ("eef_return_error", "eef_return_ori_error")} for d in dec],
                       trunks=[dict(seed=r["seed"], **r["trunk"]) for r in rows]), open(os.path.join(S0, part + ".json"), "w"), indent=1)
        return tot
    dec = [d for r in rows for d in r["decisions"]]
    ctrl = [c for r in rows for c in r["control"]]
    nd = len(dec)
    steps = sorted({d["step"] for d in dec})
    tot = dict(n_episodes=n, seeds=[S0B_SEEDS[0], S0B_SEEDS[-1]], policy=CKPT, noise=NOISE, copies=COPIES, n_decisions=nd,
               forks_damage=sum(d["fork_damage"] for d in dec), fork_share_damage=sum(d["fork_damage"] for d in dec) / max(nd, 1),
               forks_displaced=sum(d["fork_displaced"] for d in dec), fork_share_displaced=sum(d["fork_displaced"] for d in dec) / max(nd, 1),
               n_damage_hist={str(k): sum(d["n_damage"] == k for d in dec) for k in range(COPIES + 1)},
               n_displaced_hist={str(k): sum(d["n_displaced"] == k for d in dec) for k in range(COPIES + 1)},
               by_step={str(s): dict(decisions=sum(d["step"] == s for d in dec), forks_damage=sum(d["fork_damage"] for d in dec if d["step"] == s),
                                     forks_displaced=sum(d["fork_displaced"] for d in dec if d["step"] == s)) for s in steps},
               copies_total=nd * COPIES, copies_damage=sum(d["n_damage"] for d in dec), copies_displaced=sum(d["n_displaced"] for d in dec),
               copies_damage_not_displaced=sum(d["n_damage_not_displaced"] for d in dec),
               copies_displaced_not_damage=sum(d["n_displaced_not_damage"] for d in dec),
               trunk_damage_rate=sum(r["trunk"]["any_neighbour_below_95"] for r in rows) / max(n, 1),
               trunk_success_rate=sum(r["trunk"]["success"] for r in rows) / max(n, 1),
               trunk_matches_unforked=sum(r["trunk_matches_unforked"] for r in rows), wall_s_sum=float(sum(r["wall_s"] for r in rows)))
    json.dump(dict(totals=tot, decisions=dec, trunks=[dict(seed=r["seed"], trunk_matches_unforked=r["trunk_matches_unforked"], **r["trunk"]) for r in rows]),
              open(os.path.join(S0, "s0b.json"), "w"), indent=1)
    ctot = dict(n_episodes=len({c["seed"] for c in ctrl}), n_decisions=len(ctrl), copies=COPIES, all_identical=sum(c["all_identical"] for c in ctrl),
                passed=bool(len(ctrl) > 0 and all(c["all_identical"] for c in ctrl)),
                restore_transparent_episodes=f"{sum(r['trunk_matches_unforked'] for r in rows)}/{n} forked trunks end bit-identically to the same episode run with no snapshot/restore")
    json.dump(dict(totals=ctot, decisions=ctrl), open(os.path.join(S0, "s0b_control.json"), "w"), indent=1)
    return dict(s0b=tot, control=ctot)


if __name__ == "__main__":
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("s0a", "s0b", "undo", "undo2", "selftest", "summary", "summary_undo", "summary_undo2"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--shard", default="0/1", help="i/n: this process handles seeds[i::n] (to add a worker later; no summary unless 0/1)")
    a = ap.parse_args()
    os.makedirs(S0, exist_ok=True)
    if a.part == "selftest":                                       # dev seed outside every registered range; 4 copies; writes to a scratch folder
        R = Runner()
        d = os.path.join(S0, "selftest"); os.makedirs(d, exist_ok=True)
        t0 = time.time()
        r = s0b_episode(R, 69000, control=True, out_dir=d, copies=4)
        print(dict(trunk_matches_unforked=r["trunk_matches_unforked"], trunk=r["trunk"]["cereal_final"], unforked=r["unforked"]["cereal_final"],
                   steps=(r["trunk"]["steps"], r["unforked"]["steps"]), success=(r["trunk"]["success"], r["unforked"]["success"]), wall=time.time() - t0))
        for x in r["decisions"]:
            print("decision", x)
        for x in r["control"]:
            print("control", x)
    elif a.part in ("summary_undo", "summary_undo2"):
        print(json.dumps(summarise(a.part[8:]), indent=1))
    elif a.part == "summary":
        print(json.dumps(dict(s0a=summarise("s0a") if glob.glob(os.path.join(S0, "s0a_eps", "*.json")) else None,
                              s0b=summarise("s0b") if glob.glob(os.path.join(S0, "s0b_eps", "*.json")) else None), indent=1))
    else:
        si, sn = (int(x) for x in a.shard.split("/"))
        seeds = list(dict(s0a=S0A_SEEDS, s0b=S0B_SEEDS, undo=UNDO_SEEDS, undo2=UNDO2_SEEDS)[a.part])[si::sn]
        w = max(1, min(a.workers, 2))
        with mp.get_context("spawn").Pool(w) as pool:
            pool.map(_worker, [(a.part, seeds[i::w]) for i in range(w)])
        if sn == 1:
            print(json.dumps(summarise(a.part), indent=1))
