"""Clean exterior-surface FPS keypoints for rigid objects (0% internal cut-plane points + 8 dedicated base-rim points).

Fixes two bugs found in eval/wm_points.py on multi-piece GSO meshes (98% have 32 convex collision pieces):
  1. wm_points.body_points sampled all 32 per-piece hulls, placing a median of 48.4% (up to 63.3%) of points on hidden
     internal cut planes between pieces.
  2. Random sampling left 34.1% of scanned objects with <8 points within 3 mm of the base (min 2 pts), corrupting the
     support-margin features.

Here every object gets K = 24 deterministic body-frame keypoints (metres):
  - Slots 0..7  (8 base-rim points): evenly spaced around the 2D convex hull perimeter of the collision vertices within
    3 mm of z_min (the exact physical tipping footprint on the table).
  - Slots 8..23 (16 exterior FPS points): Farthest-Point Sampling (seeded from the 8 base points) over the true exterior
    surface (visual scan mesh when present, else outer collision hull; exact corners/rims for boxes/cylinders).

Writes: results/program_b/wm_gso/ext_kpts/<layout>.npz  (kpts (8, 24, 3) float32, bodies (n,))
usage: MUJOCO_GL=glfw PNP_NOBJ=8 PNP_VARY=1 .venv/bin/python eval/wm_extpts.py dev|sites"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("PNP_NOBJ", "8")
os.environ.setdefault("PNP_VARY", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

KDIR = ROOT / "results/program_b/wm_gso/ext_kpts"
NOB, NK, NBASE = 8, 24, 8
SITES = ("t3", "h28", "k03", "h17", "h05", "h35", "k09", "k05", "k16")


def _quat_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _sample_perimeter_2d(xy, n=NBASE):
    """Sample n evenly-spaced points along the 2D convex hull perimeter of xy."""
    if len(xy) < 3:
        idx = np.arange(n) % max(len(xy), 1)
        return xy[idx] if len(xy) else np.zeros((n, 2))
    try:
        hull = ConvexHull(xy)
        poly = xy[hull.vertices]
    except Exception:
        poly = xy
    # Perimeter arc-length parameterization
    p_next = np.roll(poly, -1, axis=0)
    seg = np.linalg.norm(p_next - poly, axis=1)
    tot = float(seg.sum())
    if tot < 1e-9:
        return np.repeat(poly[:1], n, axis=0)
    cum = np.r_[0.0, np.cumsum(seg)]
    targets = np.linspace(0.0, tot, n, endpoint=False)
    out = np.zeros((n, 2), dtype=np.float64)
    for i, s in enumerate(targets):
        j = int(np.searchsorted(cum, s, side="right")) - 1
        j = min(j, len(poly) - 1)
        frac = (s - cum[j]) / max(seg[j], 1e-12)
        out[i] = poly[j] + frac * (p_next[j] - poly[j])
    return out


def _fps(pool, seed_pts, n_pick):
    """Deterministic Farthest-Point Sampling of n_pick points from pool, initialized with seed_pts."""
    pool = np.asarray(pool, dtype=np.float64)
    if len(pool) <= n_pick:
        pad = np.repeat(pool[:1], n_pick - len(pool), axis=0) if len(pool) else np.zeros((n_pick, 3))
        return np.concatenate([pool, pad], axis=0)[:n_pick]
    # Min squared dist to already-chosen points (starting with seed_pts)
    d2 = np.min(((pool[:, None, :] - seed_pts[None, :, :]) ** 2).sum(-1), axis=1)
    chosen = np.zeros((n_pick, 3), dtype=np.float64)
    for i in range(n_pick):
        idx = int(np.argmax(d2))
        chosen[i] = pool[idx]
        nd2 = ((pool - chosen[i]) ** 2).sum(-1)
        d2 = np.minimum(d2, nd2)
    return chosen


def _mesh_verts(m, g):
    i = m.geom_dataid[g]
    v0, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]
    V = m.mesh_vert[v0:v0 + nv].astype(np.float64)
    R = _quat_R(m.geom_quat[g])
    return V @ R.T + m.geom_pos[g]


def body_keypoints(m, b):
    """Extract K=24 clean exterior keypoints (8 base-rim + 16 exterior FPS) in body frame for MuJoCo body b."""
    col_geoms = []
    vis_meshes = []
    for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
        is_col = not (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0)
        if is_col:
            col_geoms.append(g)
        elif int(m.geom_type[g]) == 7:
            vis_meshes.append(g)

    # Pure single primitive fast & exact path
    if len(col_geoms) == 1 and int(m.geom_type[col_geoms[0]]) in (5, 6):
        g = col_geoms[0]
        t = int(m.geom_type[g])
        s = m.geom_size[g].astype(np.float64)
        R = _quat_R(m.geom_quat[g])
        pos = m.geom_pos[g].astype(np.float64)
        if t == 6:  # box: 8 base-rim (4 corners + 4 edge midpoints), 8 top-rim, 4 side midpoints + 4 face centres
            hx, hy, hz = s[0], s[1], s[2]
            base = np.array([
                [-hx, -hy, -hz], [0, -hy, -hz], [hx, -hy, -hz], [hx, 0, -hz],
                [hx, hy, -hz], [0, hy, -hz], [-hx, hy, -hz], [-hx, 0, -hz],
            ])
            top = base.copy()
            top[:, 2] = hz
            mid = np.array([
                [-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0],
                [0, -hy, 0], [hx, 0, 0], [0, hy, 0], [-hx, 0, 0],
            ])
            pts = np.concatenate([base, top, mid], axis=0)
        else:  # cylinder: 8 bottom rim, 8 top rim, 8 mid rim (offset by pi/8)
            r, hz = s[0], s[1]
            a0 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            a1 = a0 + np.pi / 8
            base = np.c_[r * np.cos(a0), r * np.sin(a0), np.full(8, -hz)]
            top = np.c_[r * np.cos(a0), r * np.sin(a0), np.full(8, hz)]
            mid = np.c_[r * np.cos(a1), r * np.sin(a1), np.zeros(8)]
            pts = np.concatenate([base, top, mid], axis=0)
        return (pts @ R.T + pos).astype(np.float32)

    # Scanned multi-piece mesh path:
    # 1. Collision vertices define exact resting z_min and true 2D physical tipping footprint.
    col_v = np.concatenate([_mesh_verts(m, g) for g in col_geoms if int(m.geom_type[g]) == 7], axis=0)
    zmin = float(col_v[:, 2].min())
    base_mask = col_v[:, 2] <= zmin + 0.003
    if base_mask.sum() < 4:
        base_mask = col_v[:, 2] <= np.percentile(col_v[:, 2], 5)
    base_xy = _sample_perimeter_2d(col_v[base_mask, :2], NBASE)
    base_pts = np.c_[base_xy, np.full(NBASE, zmin)]

    # 2. Exterior surface pool: use visual mesh vertices (strictly exterior, 0% internal piece faces!)
    #    if present; otherwise outer convex hull vertices of the combined collision geometry.
    if vis_meshes:
        ext_pool = np.concatenate([_mesh_verts(m, g) for g in vis_meshes], axis=0)
    else:
        ext_pool = col_v[ConvexHull(col_v).vertices]

    # Subsample deterministically if mesh has >4000 verts so FPS is instant (<2 ms/obj)
    if len(ext_pool) > 4000:
        idx = np.linspace(0, len(ext_pool) - 1, 4000, dtype=int)
        ext_pool = ext_pool[idx]
    upper_pts = _fps(ext_pool, base_pts, NK - NBASE)
    return np.concatenate([base_pts, upper_pts], axis=0).astype(np.float32)


def extract_layouts(names, static_of=None):
    import mujoco
    import pnp_task as P
    import wm_gso as G

    KDIR.mkdir(parents=True, exist_ok=True)
    bad = []
    for c in names:
        m = mujoco.MjModel.from_xml_path(str(P.scene_xml(c)))
        bods = [i for i in range(m.nbody) if m.body(i).name == "obj" or (m.body(i).name[:1] == "n" and m.body(i).name[1:].isdigit())]
        bods = sorted(bods, key=lambda i: (m.body(i).name != "obj", int(m.body(i).name[1:]) if m.body(i).name != "obj" else -1))[:NOB]
        kpts = np.zeros((NOB, NK, 3), np.float32)
        for n, b in enumerate(bods):
            kpts[n] = body_keypoints(m, b)
        if static_of is not None:
            class _S:
                pass
            s = _S()
            s.model, s.bodies, s.mj = m, bods, mujoco
            st = G.static2(s)
            ref = static_of(c)
            if ref is not None and not np.allclose(st[:, :6], ref[:, :6], atol=2e-4):
                bad.append(c)
        np.savez(KDIR / f"{c}.npz", kpts=kpts, bodies=np.array([m.body(b).name for b in bods]))
    print(f"ext_kpts: {len(names)} layouts saved to {KDIR}; slot mismatches={len(bad)} {bad[:5]}", flush=True)
    return bad


def main():
    mode = sys.argv[1]
    if mode == "sites":
        import gen_heldout  # noqa: F401
        import pnp_heldobj  # noqa: F401
        extract_layouts(SITES, lambda c: np.load(ROOT / f"results/program_b/wm_gso/site/{c}_held.npz")["S"][0])
    elif mode == "dev":
        import icwm_scenes as IS
        names = [f"g{i:03d}" for i in range(100)] + [f"m{i:03d}" for i in range(100)]
        extract_layouts(names)
    elif mode == "all":
        import icwm_scenes as IS
        extract_layouts(IS.NAMES)
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
