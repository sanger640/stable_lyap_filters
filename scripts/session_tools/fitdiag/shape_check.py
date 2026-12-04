"""Shape check (user 2026-12-03 "yes queue the scaling curve and do the shape check"): do the world model's misses on the site layouts
concentrate on objects whose real shape the 12-number box summary misdescribes?
  feats <layout> <out.json>   (run with SITE_LAYOUT=<layout>): per object slot, from the MuJoCo model at reset:
      kind (mesh / primitive), fill = volume / bounding-box volume, base = support-footprint area (convex hull of the points within 3 mm of
      the bottom) / bounding-box footprint, tip = real tipping distance (COM to nearest edge of the support hull, horizontal) / the box
      summary's (COM to nearest box-footprint edge); tip < 1: the real object tips more easily than its box summary says
  objfit <model.pt> <feats dir> <out.json>: per object, on each layout's held windows (rollout on its own predictions, as wm_v3.fit):
      true new failure of THAT object vs predicted -> per-object recall / false alarms, grouped by shape"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "eval")


def _pts_vol(m, d, g, mj):
    t = int(m.geom_type[g]); s = m.geom_size[g]; R = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g]
    if t == 7:                                                     # mesh
        i = m.geom_dataid[g]; v0, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]; f0, nf = m.mesh_faceadr[i], m.mesh_facenum[i]
        V = m.mesh_vert[v0:v0 + nv].astype(float); F = m.mesh_face[f0:f0 + nf]
        vol = abs(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)
        P = V
    elif t == 6:                                                   # box
        P = s * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]); vol = 8 * np.prod(s)
    elif t == 5:                                                   # cylinder
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False); P = np.concatenate([np.c_[s[0] * np.cos(a), s[0] * np.sin(a), np.full(48, z)] for z in (-s[1], s[1])])
        vol = np.pi * s[0] ** 2 * 2 * s[1]
    else:                                                          # sphere / capsule / ellipsoid: sampled ellipsoid
        r = np.array([s[0], s[0], s[0] + (s[1] if t == 3 else 0)]) if t in (2, 3) else s[:3]
        u = np.random.default_rng(0).normal(size=(400, 3)); P = u / np.linalg.norm(u, axis=1, keepdims=True) * r; vol = 4 / 3 * np.pi * np.prod(r)
    return P @ R.T + c, vol


def _hull_edge_dist(xy, p):
    from scipy.spatial import ConvexHull
    if len(xy) < 3:
        return 0.0, 0.0
    try:
        h = ConvexHull(xy)
    except Exception:  # noqa: BLE001  (degenerate: a line)
        return 0.0, 0.0
    eq = h.equations                                               # a x + b y + c <= 0 inside
    return float(h.volume), float(max(0.0, -(eq[:, :2] @ p + eq[:, 2]).max()))


def feats(layout, out):
    import wm_site as WS  # noqa: F401  (registers the layout)
    import pnp_task as P
    import wm_gso as G
    sim = P.PnpSim(layout); sim.reset(int(os.environ.get("SEED", 300000)))
    m, d = sim.model, sim.data; st = G.static2(sim); rows = []
    for n, b in enumerate(sim.bodies[:8]):
        pts, vol, mesh = [], 0.0, False
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue                                           # visual-only geoms
            p_, v_ = _pts_vol(m, d, g, sim.mj); pts.append(p_); vol += v_; mesh |= int(m.geom_type[g]) == 7
        if not pts:
            continue
        pts = np.concatenate(pts); he = st[n, 0:3]; com = d.xipos[b]
        base = pts[pts[:, 2] < pts[:, 2].min() + 0.003][:, :2]
        area, dist = _hull_edge_dist(base, com[:2])
        R = d.xmat[b].reshape(3, 3); cl = R.T @ (com - d.xpos[b]) - st[n, 3:6]      # COM in the box summary's frame (body axes)
        boxd = max(0.0, min(he[0] - abs(cl[0]), he[1] - abs(cl[1])))
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        rows.append(dict(slot=n, body=sim.model.body(b).name, kind="mesh" if mesh else "primitive", fill=round(float(vol / (8 * np.prod(he))), 3),
                         base=round(float(area / (4 * he[0] * he[1])), 3), tip=round(float(dist / boxd), 3) if boxd > 1e-4 else None,
                         height_mm=round(2000 * float(he[2]), 1), halfwidth_mm=round(1000 * float(min(he[0], he[1])), 1), upright_tilt_deg=round(tilt, 1)))
    json.dump(dict(layout=layout, objects=rows), open(out, "w"), indent=1); print(layout, json.dumps(rows)[:600])


def objfit(model, fdir, out):
    import torch
    import pnp_task as P
    import wm_d3  # noqa: F401
    import wm_icwm_bake  # noqa: F401  (WM_ARCH=icwm)
    import wm_v3 as W3
    V, NO = W3.V, W3.NO
    wm = W3.load(model, "cpu"); res = {}
    for L in ("t3", "h28", "k03", "h17", "h05", "h35", "k09", "k05", "k16"):
        d = np.load(f"results/program_b/wm_gso/site/{L}_held.npz"); X, U, S = d["X"], d["U"], d["S"]; x = torch.as_tensor(X[:, 0]); st = torch.as_tensor(S)
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(U[:, 2 * t:2 * t + 2]))
        o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13); o1p = x.numpy()[:, :NO * 13].reshape(-1, NO, 13); o1t = X[:, -1, :NO * 13].reshape(-1, NO, 13)
        ex = S[:, :, 12] > 0.5; t0 = V._tilt(o0)
        nf = lambda o1: (((V._tilt(o1) >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG)) | ((o1[..., 2] < P.TABLE_Z - 0.02) & (o0[..., 2] >= P.TABLE_Z - 0.02))) & ex
        tf, pf = nf(o1t), nf(o1p); F = {r["slot"]: r for r in json.load(open(f"{fdir}/{L}.json"))["objects"]}
        res[L] = [dict(**F.get(j, {"slot": j}), true_fail=int(tf[:, j].sum()), caught=int((tf[:, j] & pf[:, j]).sum()),
                       false_alarm=int((~tf[:, j] & pf[:, j]).sum()), windows=int(ex[:, j].sum())) for j in range(NO) if ex[:, j].any()]
    json.dump(res, open(out, "w"), indent=1)
    rows = [r for L in res for r in res[L] if r["true_fail"] > 0]
    print("objects with true failures", len(rows))
    for L in res:
        for r in res[L]:
            if r["true_fail"] or r["false_alarm"]:
                print(L, r.get("slot"), r.get("kind"), "fill", r.get("fill"), "base", r.get("base"), "tip", r.get("tip"), "h", r.get("height_mm"),
                      "fails", r["true_fail"], "caught", r["caught"], "FA", r["false_alarm"], "of", r["windows"])


if __name__ == "__main__":
    a = sys.argv[1:]
    {"feats": lambda: feats(a[1], a[2]), "objfit": lambda: objfit(a[1], a[2], a[3])}[a[0]]()
