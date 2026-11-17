"""Exact speedups for the CPU simulator used by the pick-and-place filter (user 2026-11-17, tier 1).
DirectJengaSim.execute computes the max block tilt after every physics substep and returns it; nothing in the pick-and-place pipeline
reads that value, and reading it does not change the state. The fast execute skips it (returns None). The controller does the same
arithmetic in the same order, with preallocated buffers and the target rotation matrix cached per commanded orientation.
Simulation states are bit-identical to the original. Applied only when JF_FAST=1 (patch())."""
import numpy as np


def patch():
    import jenga_short_held_tails as JS
    C = JS.DirectJengaSim

    def _control(self):
        m, d, mj = self.model, self.data, self.mj
        buf = self.__dict__.get("_fbuf")
        if buf is None:
            buf = self._fbuf = {"jac": np.zeros((6, m.nv)), "key": None, "T": np.zeros(9)}
        key = self.orientation.tobytes()
        if key != buf["key"]:
            buf["T"] = np.zeros(9); mj.mju_quat2Mat(buf["T"], self.orientation); buf["key"] = key
        current_matrix = d.site_xmat[self.site].reshape(3, 3)
        error = buf["T"].reshape(3, 3) @ current_matrix.T
        dr = np.array([error[2, 1] - error[1, 2], error[0, 2] - error[2, 0], error[1, 0] - error[0, 1]]) * 0.5
        jac = buf["jac"]; jac[:] = 0.0
        mj.mj_jacSite(m, d, jac[:3], jac[3:], self.site)
        velocity = jac @ d.qvel
        wrench = np.hstack([500 * (self.target - d.site_xpos[self.site]) - 30 * velocity[:3], 20 * dr - 0.5 * velocity[3:]])
        d.ctrl[:7] = (jac.T @ wrench - 0.1 * d.qvel)[:7]
        d.ctrl[7] = self.gripper

    def execute(self, action, trace=None):
        if trace is not None:
            return C._orig_execute(self, action, trace)
        action = np.asarray(action, np.float32)
        self.target = action[:3].astype(float)
        if action[3] > 0.9:
            self.gripper = 0.0
        elif action[3] < -0.9:
            self.gripper = 110.0
        step, m, d = self.mj.mj_step, self.model, self.data
        for _ in range(self.steps_per_action):
            self._control()
            step(m, d)
        return None

    if not hasattr(C, "_orig_execute"):
        C._orig_execute, C._orig_control = C.execute, C._control
        C.execute, C._control = execute, _control
