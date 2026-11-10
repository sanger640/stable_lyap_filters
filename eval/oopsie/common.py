"""OopsieVerse shelve_item helpers (run with /home/corey/wksp/oopsieverse/venv, PYTHONNOUSERSITE=1, cwd = the oopsieverse repo)."""
import os
import sys

import numpy as np

REPO = "/home/corey/wksp/oopsieverse/repo"
sys.path.insert(0, REPO); sys.path.insert(1, os.path.join(REPO, "oopsiebench"))
os.environ.setdefault("MUJOCO_GL", "egl")
NEIGH = ("wine_1", "wine_glass", "wine_2", "flour_bag")


def make_env(cameras=("shelve_item_left",), size=256, render=True):
    from robosuite.controllers import load_composite_controller_config
    from envs.registry import EnvironmentRegistry
    cfg = EnvironmentRegistry.get("shelve_item")
    return cfg.damageable_class(robots=cfg.robot, controller_configs=load_composite_controller_config(robot=cfg.robot), translucent_robot=False,
                                has_renderer=False, has_offscreen_renderer=render, render_camera=cfg.camera_name, ignore_done=True,
                                use_camera_obs=render, camera_names=list(cameras), camera_widths=size, camera_heights=size, camera_depths=False,
                                low_dim=not render, control_freq=cfg.control_freq)


def obj_pos(env, name):
    return np.array(env.sim.data.body_xpos[env.obj_body_id[name]])


def eef(env):
    return np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]])
