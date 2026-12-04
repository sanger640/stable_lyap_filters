"""Surface-point object input for the world model (pnp_protocol state_filter_v2.wm_gso.surface_points; user 2026-12-03 "lets just do
purely surface points as inputs nothing else", then "yes go ahead with all four arms, hull points"). Shape check
(shapecheck/objfit_ctx0.json): the 0.64 model catches 0.68 of primitive objects' failures but 0.44 of scanned objects', treating them as
more stable than they are; the 12-number box summary cannot tell two objects with the same box apart.
Points: P = 128 per object, area-weighted on the collision surface (meshes: their convex hull, which is what MuJoCo collides), body
frame, metres / 0.05. Encoder: shared per-point MLP (3 -> 64 -> 128), max-pool, zero-initialised linear layer added to the object token.
Arms (fine-tuned from the 0.64 model = v1 context-zeroed, icwm_headroom/start_ctx0_v3fmt.pt; v1's 1,000 scenes; v3 loss + input noise;
AdamW 3e-4 cosine; equal steps; descriptor columns 'hidden' = zeroed for the model, exists flag always kept as the padding mask):
  pts       points only: all 12 descriptor columns hidden                                   (the user's proposal)
  ptsphys   points + mass, friction, COM: half-extents, box centre and gyration hidden
  ctrl      the 12-number box summary, no points (same fine-tuning: any gain is not the extra steps)
  shuf      as pts, but every object gets the points of a random other object (fixed draw): does the model use the shape?
  points <names|all> | sites    -> results/program_b/wm_gso/points_hull/<layout>.npz  (pts (8, P, 3) body frame, m)
  train <arm> <out.pt> <steps>  fit <arm> <arm.pt> <out.json>  (9 site layouts: window recall / false alarms as wm_v3.fit + per-object
                                recall split primitive / scanned, as shapecheck)
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_points.py train pts results/program_b/wm_gso/points_wm/pts.pt 20000"""
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = Path(__file__).resolve().parent.parent
PDIR = ROOT / "results/program_b/wm_gso/points_hull"           # hull points (user 2026-12-03 "hull points"); points/ = mesh surface
START = ROOT / "results/program_b/wm_gso/icwm_headroom/start_ctx0_v3fmt.pt"
NP_, NOB = 128, 8
SITES = ("t3", "h28", "k03", "h17", "h05", "h35", "k09", "k05", "k16")


# ------------------------------------------------------------------------------------------------ points from the MuJoCo model
def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _tris(m, g):
    """collision surface of geom g as triangles in the GEOM frame"""
    t = int(m.geom_type[g]); s = m.geom_size[g]
    if t == 7:                                                     # MuJoCo collides a mesh through its convex hull: sample the hull
        from scipy.spatial import ConvexHull
        i = m.geom_dataid[g]; v0, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]
        V = m.mesh_vert[v0:v0 + nv].astype(float); return V[ConvexHull(V).simplices]
    if t == 6:
        c = s * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        q = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        return np.array([tri for a, b, cc, d in q for tri in ((c[a], c[b], c[cc]), (c[a], c[cc], c[d]))])
    if t == 5:
        n = 48; a = np.linspace(0, 2 * np.pi, n + 1); r, h = s[0], s[1]; T = []
        for k in range(n):
            p = lambda ang, z: np.array([r * np.cos(ang), r * np.sin(ang), z])
            T += [(p(a[k], -h), p(a[k + 1], -h), p(a[k + 1], h)), (p(a[k], -h), p(a[k + 1], h), p(a[k], h)),
                  (np.array([0, 0, h]), p(a[k], h), p(a[k + 1], h)), (np.array([0, 0, -h]), p(a[k + 1], -h), p(a[k], -h))]
        return np.array(T)
    raise ValueError(f"geom type {t} not handled")


def body_points(m, b, rng):
    T = []
    for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        tr = _tris(m, g); R = _quat_R(m.geom_quat[g]); T.append(tr @ R.T + m.geom_pos[g])
    T = np.concatenate(T); ar = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(len(T), NP_, p=ar / ar.sum()); u, v = rng.random(NP_), rng.random(NP_); fl = u + v > 1; u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
    t = T[k]; return (t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])).astype(np.float32)


def points(names, static_of=None):
    """per layout: (8, P, 3) points; checks the slot order against the recorded descriptor table (half-extents / box centre)"""
    import mujoco
    import pnp_task as P
    import wm_gso as G
    PDIR.mkdir(parents=True, exist_ok=True); bad = []
    for c in names:
        m = mujoco.MjModel.from_xml_path(str(P.scene_xml(c)))
        bods = [i for i in range(m.nbody) if m.body(i).name == "obj" or (m.body(i).name[:1] == "n" and m.body(i).name[1:].isdigit())]
        bods = sorted(bods, key=lambda i: (m.body(i).name != "obj", int(m.body(i).name[1:]) if m.body(i).name != "obj" else -1))[:NOB]
        pts = np.zeros((NOB, NP_, 3), np.float32)
        for n, b in enumerate(bods):
            pts[n] = body_points(m, b, np.random.default_rng([20261203, 77, zlib.crc32(c.encode()), n]))
        if static_of is not None:
            class _S:
                pass
            s = _S(); s.model, s.bodies, s.mj = m, bods, mujoco; st = G.static2(s); ref = static_of(c)
            if ref is not None and not np.allclose(st[:, :6], ref[:, :6], atol=2e-4):
                bad.append(c)
        np.savez(PDIR / f"{c}.npz", pts=pts, bodies=np.array([m.body(b).name for b in bods]))
    print("points", len(names), "layouts; slot-order mismatches", bad[:10], len(bad), flush=True)
    return bad


# ------------------------------------------------------------------------------------------------ model
ARMS = ("pts", "ptsphys", "ctrl", "shuf", "contact", "contact_shuf")
HIDE = {"pts": list(range(12)), "shuf": list(range(12)), "ptsphys": [0, 1, 2, 3, 4, 5, 10], "ctrl": [], "contact": [], "contact_shuf": []}
NPAIR, NDIR = 128, 8                                         # contact arms: points per object for closest-point search, support directions
NCF = NDIR + 2 + 6 + 5


def contact_feats(x, s13, pb):
    """per-object contact geometry from the POSED hull points (contact arms; user 2026-12-04 'go ahead with the contact features build'):
    support: margins of the COM inside the support footprint (points within 3 mm of the object's lowest point) along 8 world-xy
    directions, COM height above the lowest point, lowest point above the table; nearest neighbour: closest-point distance, offset,
    height of the touched point on this object (fraction of its height), soft count of neighbours within ~5 mm; hand (9 finger / palm
    points): distance, offset, touched height. No gradient (inputs computed from the state). -> (B, NO, NCF), clamped to +-10"""
    import torch
    import pnp_task as P
    import wm_d3 as D3
    import wm_icwm2 as I2
    NO, D1 = I2.NO, I2.D1
    with torch.no_grad():
        B = len(x); o = x[:, :NO * 13].view(B, NO, 13); ex = s13[..., 12] > 0.5
        q = o[..., 3:7] / o[..., 3:7].norm(dim=-1, keepdim=True).clamp(min=1e-6); R = D3._qmat(q)
        pw = o[..., None, :3] + torch.einsum("bnij,bnpj->bnpi", R, pb)                       # (B, NO, P, 3) world
        z = pw[..., 2]; zmin = z.min(-1).values; zmax = z.max(-1).values; hgt = (zmax - zmin).clamp(min=0.005)
        com = o[..., :3] + torch.einsum("bnij,bnj->bni", R, s13[..., 6:9])
        ang = torch.arange(NDIR, device=x.device) * (2 * torch.pi / NDIR); dirs = torch.stack([ang.cos(), ang.sin()], -1)     # (NDIR, 2)
        rel = pw[..., :2] - com[..., None, :2]; proj = torch.einsum("bnpk,dk->bnpd", rel, dirs)
        sup = (z < zmin[..., None] + 0.003)[..., None]; marg = proj.masked_fill(~sup, -1.0).max(2).values           # (B, NO, NDIR)
        f_sup = torch.cat([marg / 0.01, ((com[..., 2] - zmin) / 0.05)[..., None], ((zmin - P.TABLE_Z) / 0.01)[..., None]], -1)
        pa = pw[:, :, :NPAIR]                                                                # (B, NO, NP2, 3)
        bad = (~ex[:, None, :]) | torch.eye(NO, dtype=torch.bool, device=x.device)[None]
        dv, di = [], []
        for i_ in range(NO):                                                                 # one object at a time (memory)
            d = torch.cdist(pa[:, i_:i_ + 1].expand(B, NO, NPAIR, 3).reshape(B * NO, NPAIR, 3), pa.reshape(B * NO, NPAIR, 3)).view(B, NO, NPAIR * NPAIR)
            m_ = d.min(-1); dv.append(m_.values); di.append(m_.indices)
        dij = torch.stack(dv, 1).masked_fill(bad, 1.0); idx = torch.stack(di, 1)            # (B, i, j)
        j = dij.argmin(-1); dmin = dij.gather(-1, j[..., None])[..., 0]                       # nearest neighbour per object
        flat = idx.gather(-1, j[..., None])[..., 0]; pi_, pj_ = flat // NPAIR, flat % NPAIR
        bi = torch.arange(B, device=x.device)[:, None].expand(B, NO); ni = torch.arange(NO, device=x.device)[None].expand(B, NO)
        ci = pa[bi, ni, pi_]; cj = pa[bi, j, pj_]
        f_nb = torch.cat([(dmin / 0.01)[..., None], (cj - ci) / 0.01, ((ci[..., 2] - zmin) / hgt)[..., None],
                          torch.exp(-dij / 0.005).masked_fill(bad, 0).sum(-1, keepdim=True)], -1)
        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        fw = hp[:, None] + torch.einsum("bij,bfj->bfi", D3._qmat(hq / hq.norm(dim=-1, keepdim=True).clamp(min=1e-6)), D3._fingers(fg))   # (B, 9, 3)
        dh = (pw[:, :, :, None] - fw[:, None, None]).norm(dim=-1).flatten(2); mh = dh.min(-1); ph = mh.indices // fw.shape[1]; fh = mh.indices % fw.shape[1]
        cpi = pw[bi, ni, ph]; cph = fw[bi, fh]
        f_h = torch.cat([(mh.values / 0.01)[..., None], (cph - cpi) / 0.01, ((cpi[..., 2] - zmin) / hgt)[..., None]], -1)
        f = torch.cat([f_sup, f_nb, f_h], -1).clamp(-10, 10) * ex[..., None]
    return f


def build(arm, d=128):
    import torch
    from torch import nn
    import wm_icwm2 as I2
    net = I2.build2("none", 0, d); b = net.ic.base
    b.load_state_dict(torch.load(START, map_location="cpu"))
    if arm == "ctrl":
        return net
    if arm.startswith("contact"):
        net.ce = nn.Sequential(nn.Linear(NCF, 128), nn.ReLU(), nn.Linear(128, d)); nn.init.zeros_(net.ce[2].weight); nn.init.zeros_(net.ce[2].bias)
        net.pf = net.ce[2]                                                        # (|pf| printout)
        eo1 = b.eo

        class EOc(nn.Module):
            def __init__(self):
                super().__init__(); self.eo = eo1; self.add = None

            def forward(self, tok):
                return self.eo(tok) + self.add
        b.eo = EOc(); fwd1 = net.forward

        def forward_c(x, st, cmd2):
            B = len(x); pb = st[..., 13:].reshape(B, I2.NO, NP_, 3)
            b.eo.add = net.ce(contact_feats(x, st[..., :13], pb))
            try:
                return fwd1(x, st[..., :13], cmd2)
            finally:
                b.eo.add = None
        net.forward = forward_c
        return net
    net.pe = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU()); net.pf = nn.Linear(128, d)
    nn.init.zeros_(net.pf.weight); nn.init.zeros_(net.pf.bias)
    eo0 = b.eo; hid = HIDE[arm]

    class EO(nn.Module):
        def __init__(self):
            super().__init__(); self.eo = eo0; self.add = None

        def forward(self, tok):
            return self.eo(tok) + self.add
    b.eo = EO(); fwd0 = net.forward

    def forward(x, st, cmd2):
        B = len(x); p = st[..., 13:].reshape(B, I2.NO, NP_, 3) / 0.05
        s13 = st[..., :13].clone(); s13[..., hid] = 0
        b.eo.add = net.pf(net.pe(p).max(2).values) * st[..., 12:13]
        try:
            return fwd0(x, s13, cmd2)
        finally:
            b.eo.add = None
    net.forward = forward
    return net


def _pool():
    """all existing objects' point sets in v1's 1,000 training scenes (the shuffled arm draws from it)"""
    import wm_icwm as IC
    out = []
    for f in sorted(IC.SC.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        ex = np.load(f)["static"][:, 12] > 0.5; out.append(np.load(PDIR / f.name)["pts"][ex])
    return np.concatenate(out)


def _pts_for(names, ST, arm, seed):
    """(N, 8, 3P) points per scene table row; shuf: a random pool object per (row, slot), fixed by seed"""
    P_ = np.stack([np.load(PDIR / f"{n}.npz")["pts"].reshape(NOB, -1) for n in names])
    if arm in ("shuf", "contact_shuf"):
        pool = _pool().reshape(-1, 3 * NP_); P_ = pool[np.random.default_rng(seed).integers(len(pool), size=P_.shape[:2])]
    return (P_ * (ST[..., 12:13] > 0.5)).astype(np.float32)


def train(arm, out, steps):
    import torch
    import wm_icwm as IC
    import wm_icwm2 as I2
    import wm_meta as MT
    V, W3 = I2.V, I2.W3
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    D = IC.Data(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None); ns = len(D.eps); val = max(1, min(IC.VAL, ns // 10))
    tr_sc = np.arange(ns - val); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    ST_ = D.ST if arm == "ctrl" else np.concatenate([D.ST, _pts_for(D.names, D.ST, arm, 11)], -1).astype(np.float32)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(ST_), to(D.BX), to(D.BU)
    net = build(arm).to(dev); m = W3.WMv3(net); tp = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tp, 3e-4, weight_decay=1e-4); G = IC.G
    print("points wm", arm, "scenes", ns, "(val", val, ") steps", steps, "params", sum(p.numel() for p in tp), "hidden columns", HIDE[arm],
          "points per object", 0 if arm == "ctrl" else NP_, "from", PDIR.name, flush=True)
    t0 = time.time()
    for it in range(steps):
        for g_ in opt.param_groups:
            g_["lr"] = 3e-4 * 0.5 * (1 + np.cos(np.pi * it / steps))
        scenes = rng.choice(tr_sc, G, replace=len(tr_sc) < G); _, _, prow, pg, brow, bt, bg = D.sample(rng, scenes)
        p = to(D.pw[prow]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + j] for j in range(2 * V.U)], 1)
        tg = torch.stack([S[p[:, 0] + 2 * (j + 1)] for j in range(V.U)], 1); st = ST[p[:, 2]]
        if len(brow):
            b_, t_ = to(brow), to(bt); xb = BX[b_, t_]; cmb = torch.stack([BU[b_, 2 * t_ + j] for j in range(2 * V.U)], 1)
            tgb = torch.stack([BX[b_, t_ + 1 + j] for j in range(V.U)], 1)
            x, cmd, tg = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]); st = torch.cat([st, ST[to(np.asarray(scenes))[to(bg)]]])
        net.train(); loss, lo, lh = MT.v3_loss(m, x, cmd, tg, st)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 3), "objects", round(lo, 3), "hand", round(lh, 3),
                  "|pf|", round(float(net.pf.weight.abs().mean()), 5) if arm != "ctrl" else "-", "wall_s", round(time.time() - t0), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out)
    print("saved", out, "steps", steps, "wall_s", round(time.time() - t0, 1), flush=True)


# ------------------------------------------------------------------------------------------------ offline fit on the 9 site layouts
def fit(arm, path, out):
    import torch
    import pnp_task as P
    import wm_icwm2 as I2
    V, W3, NO = I2.V, I2.W3, I2.NO
    dev = os.environ.get("WM_DEV", "cpu"); net = build(arm)
    if path != "start":                                                          # 'start': the 0.64 model itself (ctrl layout, no training)
        net.load_state_dict(torch.load(path, map_location="cpu"))
    net.to(dev).eval(); m = W3.WMv3(net)
    fdir = ROOT / "results/program_b/wm_gso/shapecheck"; res = {}; agg = {}
    for i, L in enumerate(SITES):
        d = np.load(ROOT / f"results/program_b/wm_gso/site/{L}_held.npz"); X, U, S = d["X"], d["U"], d["S"].astype(np.float32); f = d["fail"].astype(bool)
        if arm != "ctrl":
            pp = _pts_for([L], S[:1], arm, 1000 + i)[0]
            S = np.concatenate([S, np.broadcast_to(pp[None], (len(S), NOB, 3 * NP_)) * (S[..., 12:13] > 0.5)], -1).astype(np.float32)
        x = torch.as_tensor(X[:, 0], device=dev); st = torch.as_tensor(S, device=dev)
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = m.step(x, st, torch.as_tensor(U[:, 2 * t:2 * t + 2], device=dev))
        o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13); o1p = x.cpu().numpy()[:, :NO * 13].reshape(-1, NO, 13); o1t = X[:, -1, :NO * 13].reshape(-1, NO, 13)
        ex = S[:, :, 12] > 0.5; t0 = V._tilt(o0)
        nf = lambda o1: (((V._tilt(o1) >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG)) | ((o1[..., 2] < P.TABLE_Z - 0.02) & (o0[..., 2] >= P.TABLE_Z - 0.02))) & ex
        tf, pf = nf(o1t), nf(o1p); pw = pf.any(1)
        kinds = {r["slot"]: r["kind"] for r in json.load(open(fdir / f"{L}.json"))["objects"]}
        res[L] = {"windows": int(len(X)), "recall": round(float(pw[f].mean()), 4), "false alarms": round(float((~f[pw]).mean()), 4) if pw.any() else None}
        for j in range(NO):
            k = kinds.get(j)
            if k:
                a = agg.setdefault(k, [0, 0, 0, 0]); a[0] += int(tf[:, j].sum()); a[1] += int((tf[:, j] & pf[:, j]).sum()); a[2] += int((~tf[:, j] & pf[:, j]).sum()); a[3] += int(ex[:, j].sum())
    r = {"arm": arm, "model": str(path), "per layout": res, "mean recall": round(float(np.mean([v["recall"] for v in res.values()])), 4),
         "mean false alarms": round(float(np.mean([v["false alarms"] for v in res.values() if v["false alarms"] is not None])), 4),
         "k-layout mean recall": round(float(np.mean([res[L]["recall"] for L in SITES if L[0] == "k"])), 4),
         "per object": {k: {"failures": a[0], "caught": a[1], "recall": round(a[1] / max(a[0], 1), 4), "false alarms per 1000 windows": round(1000 * a[2] / max(a[3], 1), 2)} for k, a in agg.items()}}
    json.dump(r, open(out, "w"), indent=1); print(arm, json.dumps({k: v for k, v in r.items() if k != "per layout"}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "points":
        if a[1] == "sites":                       # one process per site layout (SITE_LAYOUT registers it): run by the shell loop
            import wm_site  # noqa: F401
            L = os.environ["SITE_LAYOUT"]; d = np.load(ROOT / f"results/program_b/wm_gso/site/{L}_held.npz")
            points([L], lambda c: d["S"][0])
        else:
            import icwm_scenes as IS
            names = IS.NAMES if a[1] == "all" else a[1].split(",")
            points(names, lambda c: np.load(IS.SC / f"{c}.npz")["static"] if (IS.SC / f"{c}.npz").exists() else None)
    elif a[0] == "train":
        train(a[1], a[2], int(a[3]))
    elif a[0] == "fit":
        fit(a[1], a[2], a[3])
