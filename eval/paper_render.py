"""Clean renders for the RSS paper figures (user 2026-11-27: "cleaner look"): the same MuJoCo scenes, drawn without the checker floor and
blue skybox (background = white via the segmentation pass), with brighter, softer lighting and 8x multisampling. Nothing in the simulation
changes; only the picture. Used by eval/paper_tasks.py and eval/paper_fig1.py.
usage: MUJOCO_GL=egl python eval/paper_render.py <config> <out.png> [seed]   (a test render of a layout's start state)"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
BG = np.array([255, 255, 255], np.uint8)
TABLE = (0.86, 0.855, 0.84, 1.0)
EDGE = np.array([70, 70, 70], np.float32)


def clean_model(m, size=1024):
    """brighter headlight, soft fill, larger offscreen buffer; floor hidden (it is replaced by the white background)"""
    import mujoco
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, size); m.vis.global_.offheight = max(m.vis.global_.offheight, size)
    m.vis.quality.offsamples = 8; m.vis.quality.shadowsize = 4096
    m.vis.headlight.ambient[:] = 0.32; m.vis.headlight.diffuse[:] = 0.32; m.vis.headlight.specular[:] = 0.05
    m.vis.map.haze = 0.0
    for i in range(m.nlight):
        m.light_diffuse[i] = 0.5; m.light_specular[i] = 0.1; m.light_castshadow[i] = 1
    fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if fl >= 0:
        m.geom_rgba[fl, 3] = 0.0
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table")
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == tb:
            m.geom_rgba[g] = TABLE
    return m


def camera(lookat, distance, azimuth, elevation):
    import mujoco
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat; c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


class Clean:
    """renderer for one model: rgb with white background (pixels where no visible geom is hit)"""
    def __init__(self, m, h=768, w=768):
        import mujoco
        self.mj = mujoco; self.m = clean_model(m, max(h, w)); self.r = mujoco.Renderer(self.m, height=h, width=w)
        fl = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor"); self.floor = fl

    def __call__(self, d, cam, hide=()):
        mj = self.mj
        opt = mj.MjvOption()
        self.r.update_scene(d, camera=cam, scene_option=opt); rgb = self.r.render().copy()
        self.r.enable_segmentation_rendering(); self.r.update_scene(d, camera=cam, scene_option=opt); seg = self.r.render().copy()
        self.r.disable_segmentation_rendering()
        gid = seg[..., 0].astype(np.int64); bg = (gid < 0) | (gid == self.floor) | (seg[..., 1] != self.mj.mjtObj.mjOBJ_GEOM)
        gid = np.where(bg, -1, self.m.geom_bodyid[np.clip(gid, 0, None)])   # outline per body, not per mesh piece
        rgb[bg] = BG
        e = np.zeros(gid.shape, bool)                          # thin outline where the visible geom changes (illustration look)
        e[1:] |= gid[1:] != gid[:-1]; e[:, 1:] |= gid[:, 1:] != gid[:, :-1]
        rgb[e] = (0.45 * rgb[e] + 0.55 * EDGE).astype(np.uint8)
        return rgb

    def close(self):
        self.r.close()


def main():
    import mujoco
    from PIL import Image
    import pnp_task as P
    config, out = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 140018
    sim = P.PnpSim(config); sim.reset(seed); R = Clean(sim.model)
    Image.fromarray(R(sim.data, camera((0.56, 0.03, 0.44), 0.5, 140, -30))).save(out); R.close(); sim.close(); print("wrote", out)
    del mujoco


if __name__ == "__main__":
    main()
