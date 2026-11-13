"""Per-object resting state at the end of a branch (numpy only; the SAME code for the mujoco_warp labeller and the CPU reference).

  face     int8   which body-frame axis points up: 0..5 = +x, -x, +y, -y, +z, -z (the body axis with the largest |dot| with
                  world up and its sign; from the body quaternion, no tolerance)
  support  int8   bitmask from the simulator's contact list at the end of the branch (the contacts of the last physics step):
                  1 = touching the table (the box geom of body "table"; the floor plane is NOT the table)
                  2 = touching the gripper (any geom of bodies hand, left_finger, right_finger)
                  4 = touching another task object (obj, n0, n1, ...)
                  8 = below the table: body z < TABLE_Z - 0.02 (pnp_task.failure's rule; not a contact)
                  a contact counts when it is in the contact list with dist < 0 (all geoms have margin 0 and gap 0, so this is
                  MuJoCo's own "active contact" rule dist < margin - gap)
  speed    float16  |linear velocity| of the object's free joint (m/s; the body origin = its centre of mass here)
  angspeed float16  |angular velocity| of the object's free joint (rad/s)"""
import numpy as np

BIT_TABLE, BIT_GRIPPER, BIT_OBJECT, BIT_BELOW = 1, 2, 4, 8
GRIPPER_BODIES = ("hand", "left_finger", "right_finger")


def roles(model, bodies):
    """per body id: -1 other, -2 table, -3 gripper, >= 0 index of the task object; and the objects' dof addresses"""
    role = np.full(model.nbody, -1, int)
    role[model.body("table").id] = -2
    for n in GRIPPER_BODIES:
        role[model.body(n).id] = -3
    for i, b in enumerate(bodies):
        role[b] = i
    geom_role = role[np.asarray(model.geom_bodyid)]
    dof = np.array([model.jnt_dofadr[model.body_jntadr[b]] for b in bodies])
    return geom_role, dof


def face(quat):
    """(..., 4) wxyz -> (...) int8"""
    w, x, y, z = np.moveaxis(np.asarray(quat, np.float64), -1, 0)
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1)       # world-up components of the body x, y, z axes
    j = np.abs(up).argmax(-1)
    return (2 * j + (np.take_along_axis(up, j[..., None], -1)[..., 0] < 0)).astype(np.int8)


def support(geom_role, n_world, n_obj, world, geom, dist, z, table_z):
    """contact list (world (C,), geom (C, 2), dist (C,)) + body heights z (n_world, n_obj) -> (n_world, n_obj) int8"""
    out = np.zeros((n_world, n_obj), np.int8); world = np.asarray(world); r = geom_role[np.asarray(geom)]; act = np.asarray(dist) < 0
    for a, b in ((0, 1), (1, 0)):
        m = act & (r[:, a] >= 0)
        bit = np.where(r[m, b] == -2, BIT_TABLE, np.where(r[m, b] == -3, BIT_GRIPPER, np.where(r[m, b] >= 0, BIT_OBJECT, 0))).astype(np.int8)
        np.bitwise_or.at(out, (world[m], r[m, a]), bit)
    out[np.asarray(z) < table_z - 0.02] |= BIT_BELOW
    return out


def speeds(qvel, dof):
    """qvel (..., nv), dof (n_obj,) -> speed, angspeed (..., n_obj) float64"""
    v = np.asarray(qvel, np.float64)[..., dof[:, None] + np.arange(6)]
    return np.linalg.norm(v[..., :3], axis=-1), np.linalg.norm(v[..., 3:], axis=-1)
