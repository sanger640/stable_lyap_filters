"""Batched PnpSim on mujoco_warp (probe env: Python >= 3.11, mujoco 4.x, mujoco_warp, warp). One object per layout: the
MuJoCo model of pnp_task.scene_xml on the GPU, nworld worlds, DirectJengaSim's impedance controller as a Warp kernel that runs
before every physics step, and DirectJengaSim.execute's command semantics (absolute site target, gripper > 0.9 closes,
< -0.9 opens, anything else keeps the gripper) per world. One CUDA graph holds a whole command (50 physics steps)."""
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
DP_PYTHON = os.environ.get("DP_PYTHON", "/home/corey/wksp/dp_venv/bin/python")
NJMAX, NCONMAX = int(os.environ.get("WARP_NJMAX", 1024)), int(os.environ.get("WARP_NCONMAX", 256))   # per world; 320 / 96 overflowed in clutter
                                                        # (dropped contacts -> blow-ups -> NaN critic, root-caused 2026-11-18); 1024 / 256: 0 overflows


def scene_xmls(padded=0, dual=False):
    """pnp_task.scene_xml needs jenga_short_held_tails (torch), which the probe env does not have: ask dp_venv for the paths
    (it writes the XMLs into the repo's usual simulator cache if they are not there yet); padded > 0: scene_xml_padded(c, padded)"""
    fn = f"P.scene_xml_padded(c, {padded}, {dual})" if padded else "P.scene_xml(c)"
    code = ("import sys; sys.path.insert(0, 'eval'); import pnp_task as P\n"
            "for c in P.CONFIGS: print('XML', c, " + fn + ")")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONNOUSERSITE",)}; env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run([DP_PYTHON, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    return {l.split()[1]: l.split()[2] for l in out.splitlines() if l.startswith("XML ")}


def cpu_shim(config, xml):
    """what pnp_task.restore / held and pnp_wm.perception_shift need of a PnpSim, on this env's CPU MuJoCo (no renderers)"""
    import mujoco
    import pnp_task as P
    m = mujoco.MjModel.from_xml_path(str(xml)); d = mujoco.MjData(m)
    bodies = [m.body(n).id for n in ("obj",) + tuple(f"n{i}" for i in range(len(P.CFG[config]["nb"])))]
    return types.SimpleNamespace(mj=mujoco, model=m, data=d, config=config, bodies=bodies, obj=bodies[0], table_id=m.body("table").id,
                                 fingers=[m.body(n).id for n in ("left_finger", "right_finger")], site=m.site("attachment_site").id,
                                 target=np.zeros(3), orientation=np.zeros(4), gripper=110.0, T=np.zeros(3),
                                 clear=P.clearance(config))          # clear: pnp_task.Expert reads the layout from it (PnpSim's default)


def quat2mat(q):
    """(..., 4) wxyz -> (..., 3, 3), mju_quat2Mat"""
    w, x, y, z = np.moveaxis(np.asarray(q, np.float64), -1, 0)
    return np.stack([np.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1)], -2)


class WarpPnp:
    def __init__(self, config, xml, nworld, njmax=NJMAX, nconmax=NCONMAX):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
        wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE", str(Path(sys.prefix).parent / "warp_cache")); wp.config.quiet = True
        self.wp, self.mjw, self.nworld, self.config = wp, mjw, nworld, config
        shim = cpu_shim(config, xml); mjm = self.mjm = shim.model; self.bodies = shim.bodies
        site = self.site = shim.site; nv = mjm.nv; self.nq, self.nv = mjm.nq, nv
        mujoco.mj_resetDataKeyframe(mjm, shim.data, 0); mujoco.mj_forward(mjm, shim.data)
        self.m = mjw.put_model(mjm); self.d = mjw.put_data(mjm, shim.data, nworld=nworld, nconmax=nconmax, njmax=njmax)
        if os.environ.get("WARP_TOL"):             # diagnostic only: mujoco_warp itself loosens the model's 1e-8 solver tolerance to 1e-6 (float32)
            self.m.opt.tolerance = wp.array(np.full(self.m.opt.tolerance.shape, float(os.environ["WARP_TOL"])), dtype=float)
        self.njmax, self.steps = njmax, int(round(0.1 / mjm.opt.timestep))
        self.rt = wp.zeros(nworld, dtype=wp.mat33); self.target = wp.zeros(nworld, dtype=wp.vec3); self.grip = wp.zeros(nworld, dtype=float)
        self.point = wp.zeros(nworld, dtype=wp.vec3); self.body = wp.array(np.full(nworld, int(mjm.site_bodyid[site])), dtype=int)
        self.jacp = wp.zeros((nworld, 3, nv), dtype=float); self.jacr = wp.zeros((nworld, 3, nv), dtype=float)
        self._grip_host = np.full(nworld, 110.0, np.float32); self.graph = None

        @wp.kernel(enable_backward=False)
        def point_kernel(site_xpos: wp.array2d(dtype=wp.vec3), site: int, point: wp.array(dtype=wp.vec3)):
            w = wp.tid(); point[w] = site_xpos[w, site]

        @wp.kernel(enable_backward=False)
        def ctrl_kernel(site_xpos: wp.array2d(dtype=wp.vec3), site_xmat: wp.array2d(dtype=wp.mat33), qvel: wp.array2d(dtype=float),
                        jacp: wp.array3d(dtype=float), jacr: wp.array3d(dtype=float), target: wp.array(dtype=wp.vec3),
                        rt: wp.array(dtype=wp.mat33), grip: wp.array(dtype=float), site: int, nv: int, ctrl: wp.array2d(dtype=float)):
            # DirectJengaSim._control: wrench = [500 (target - x) - 30 v, 20 dr - 0.5 w]; ctrl[:7] = (J^T wrench - 0.1 qvel)[:7]
            w = wp.tid()
            e = rt[w] * wp.transpose(site_xmat[w, site])
            dr = wp.vec3(e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]) * 0.5
            vp = wp.vec3(0.0); vr = wp.vec3(0.0)
            for j in range(nv):
                q = qvel[w, j]
                vp += wp.vec3(jacp[w, 0, j], jacp[w, 1, j], jacp[w, 2, j]) * q
                vr += wp.vec3(jacr[w, 0, j], jacr[w, 1, j], jacr[w, 2, j]) * q
            fp = 500.0 * (target[w] - site_xpos[w, site]) - 30.0 * vp
            fr = 20.0 * dr - 0.5 * vr
            for j in range(7):
                ctrl[w, j] = (jacp[w, 0, j] * fp[0] + jacp[w, 1, j] * fp[1] + jacp[w, 2, j] * fp[2]
                              + jacr[w, 0, j] * fr[0] + jacr[w, 1, j] * fr[1] + jacr[w, 2, j] * fr[2] - 0.1 * qvel[w, j])
            ctrl[w, 7] = grip[w]
        self._point_kernel, self._ctrl_kernel = point_kernel, ctrl_kernel

    def _command(self):
        wp, mjw, d = self.wp, self.mjw, self.d
        for _ in range(self.steps):
            wp.launch(self._point_kernel, dim=self.nworld, inputs=[d.site_xpos, self.site], outputs=[self.point])
            mjw.jac(self.m, d, self.jacp, self.jacr, self.point, self.body)
            wp.launch(self._ctrl_kernel, dim=self.nworld, inputs=[d.site_xpos, d.site_xmat, d.qvel, self.jacp, self.jacr, self.target, self.rt,
                                                                  self.grip, self.site, self.nv], outputs=[d.ctrl])
            mjw.step(self.m, d)

    def warm(self):
        """compile the kernels and capture the one-command graph (changes the state: call load() afterwards)"""
        if self.graph is None:
            self._command()
            with self.wp.ScopedCapture() as cap:
                self._command()
            self.graph = cap.graph

    def load(self, qpos, qvel, ctrl, warm, time, target, orientation, gripper):
        """per-world state (nworld, .) as left by pnp_task.restore (+ perception_shift) on the CPU: positions, velocities,
        controls, solver warm start, time, and the controller state (target, commanded orientation wxyz, gripper ctrl value);
        then the forward pass both of those end with"""
        wp, d = self.wp, self.d; f = np.float32
        d.qpos.assign(np.asarray(qpos, f)); d.qvel.assign(np.asarray(qvel, f)); d.ctrl.assign(np.asarray(ctrl, f))
        d.qacc_warmstart.assign(np.asarray(warm, f)); d.time.assign(np.asarray(time, f))
        d.qfrc_applied.zero_(); d.xfrc_applied.zero_()
        self.target.assign(np.asarray(target, f)); self.rt.assign(quat2mat(orientation).astype(f))
        self._grip_host = np.asarray(gripper, f).copy(); self.grip.assign(self._grip_host)
        self.mjw.forward(self.m, d); d.qacc_warmstart.assign(np.asarray(warm, f))

    def execute(self, actions):
        """one command per world: actions (nworld, 4) = site target xyz + gripper command"""
        a = np.asarray(actions, np.float32); g = self._grip_host
        g[a[:, 3] > 0.9] = 0.0; g[a[:, 3] < -0.9] = 110.0
        self.grip.assign(g); self.target.assign(np.ascontiguousarray(a[:, :3]))
        assert self.graph is not None, "call warm() before load()"
        self.wp.capture_launch(self.graph)

    def poses(self):
        """(nworld, objects, 7) float64: position, unit quaternion (wxyz) of [obj, n0, ...]"""
        p = self.d.xpos.numpy()[:, self.bodies].astype(np.float64); q = self.d.xquat.numpy()[:, self.bodies].astype(np.float64)
        return np.concatenate([p, q / np.linalg.norm(q, axis=-1, keepdims=True)], -1)

    def end_state(self):
        """poses (nworld, objects, 7) + the resting-state fields of state_fields.py per world and object, from the state the
        last physics step left: face, support (contact list of that step), speed, angspeed"""
        import pnp_task as P
        import state_fields as SF
        if not hasattr(self, "_roles"):
            self._roles = SF.roles(self.mjm, self.bodies)
        geom_role, dof = self._roles; d = self.d; p = self.poses(); n = int(d.nacon.numpy()[0])
        sup = SF.support(geom_role, self.nworld, len(self.bodies), d.contact.worldid.numpy()[:n], d.contact.geom.numpy()[:n], d.contact.dist.numpy()[:n],
                         p[:, :, 2], P.TABLE_Z)
        sp, an = SF.speeds(d.qvel.numpy(), dof)
        return p, SF.face(p[:, :, 3:]), sup, sp, an


class WarpPnpMulti(WarpPnp):
    """several layouts in ONE mujoco_warp model (user 2026-11-17, training speed): the layouts' padded scenes (pnp_task.scene_xml_padded)
    have the same topology; every per-world model field (sizes, inertia, gravcomp, ...) that differs between them is given per world.
    Worlds are grouped by layout: configs[0] gets worlds [0, nper), configs[1] [nper, 2 nper), ... Any other field that differs is an error."""

    BATCH = ("qpos0", "qpos_spring", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_subtreemass", "body_inertia",
             "body_invweight0", "body_gravcomp", "dof_invweight0", "dof_armature", "dof_damping", "geom_size", "geom_aabb", "geom_rbound",
             "geom_pos", "geom_quat", "geom_friction", "geom_margin", "geom_gap", "geom_solref", "geom_solimp", "geom_solmix", "geom_rgba",
             "jnt_pos", "jnt_axis", "site_pos", "site_quat", "actuator_acc0", "actuator_lengthrange",
             "cam_pos", "cam_quat", "cam_poscom0", "cam_pos0", "cam_mat0", "light_pos", "light_dir", "light_poscom0", "light_pos0", "light_dir0")

    def __init__(self, configs, xmls, nper, njmax=NJMAX, nconmax=NCONMAX):
        import mujoco
        import warp as wp
        super().__init__(configs[0], xmls[configs[0]], nper * len(configs), njmax, nconmax)
        self.configs, self.nper = list(configs), nper
        models = [mujoco.MjModel.from_xml_path(str(xmls[c])) for c in configs]
        nslot = sum(1 for i in range(64) if mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, f"n{i}") >= 0)
        self.bodies = [self.mjm.body(n).id for n in ("obj",) + tuple(f"n{i}" for i in range(nslot))]
        diff = []
        for name in dir(models[0]):
            v0 = getattr(models[0], name, None)
            if name.startswith("_") or not isinstance(v0, np.ndarray):
                continue
            if any(not np.array_equal(v0, getattr(mm, name)) for mm in models[1:]):
                diff.append(name)
        sleep_on = bool(models[0].opt.enableflags & int(getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", 0)))
        ignore = {"key_qpos"} | (set() if sleep_on else {"dof_length"})   # keyframes; dof_length only weights island sleeping (off here)
        diff = [n for n in diff if n not in ignore and hasattr(self.m, n)]   # fields the GPU model does not carry play no part in stepping
        bad = [n for n in diff if n not in self.BATCH]
        if bad:
            raise ValueError(f"layouts differ in fields that cannot vary per world: {bad}")
        for name in diff:
            arr = getattr(self.m, name); host = arr.numpy(); shp = host.shape[1:]
            vals = np.concatenate([np.repeat(np.asarray(getattr(mm, name), host.dtype).reshape(shp)[None], nper, 0) for mm in models])
            setattr(self.m, name, wp.array(vals, dtype=arr.dtype))
        self.batched = diff; self.graph = None
