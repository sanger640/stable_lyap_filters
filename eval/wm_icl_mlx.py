"""Track 2 Unfrozen In-Context World Model in MLX (pnp_protocol state_filter_v2.wm_gso.mlx_icl_kc5).

Builds directly on KC4's clean ExtKptWM(use_aa=True) + purely kinematic regime-balanced sampler (ZERO failure taxonomy)
and adds per-object body-frame contact-clip cross-attention trained END-TO-END (UNFROZEN, 100% self-supervised dynamics):
  - nom_noctx   : unfrozen ExtKptWM with hidden physics descriptors (static_nom: COM=0, mass=0.05, fric=1.0), no context
  - oracle_true : identical ExtKptWM with TRUE (COM, mass, friction) descriptors visible, no context (upper-bound ceiling)
  - icl_extkpt  : unfrozen ExtKptWM with static_nom + per-object body-frame contact-clip 4-head cross-attention

Evaluates on 60 completely UNSEEN held-out test instances (20 unseen layouts g080-g099 x 3 hidden-physics draws) across:
  - matched          : context clips from episodes 0-1 + probe of the SAME (unseen layout L, true draw d)
  - matched_taskonly : context clips from task episodes 0-1 ONLY (no probe) of the SAME (L, d)
  - wrong_draw       : context clips from episodes 0-1 + probe of the SAME unseen layout L, DIFFERENT draw d' != d
  - empty            : zero context clips (pure zero-shot prior)
Plus post-hoc frozen ridge probe R^2 from learned context embeddings z_i to true hidden (com_dx, com_dy, com_dz, log_m, log_f).

usage:
  .venv/bin/python eval/wm_icl_mlx.py smoke
  .venv/bin/python eval/wm_icl_mlx.py train <arm> <out.safetensors> <steps> [every]
  .venv/bin/python eval/wm_icl_mlx.py eval <arm> <model.safetensors> <out.json>
"""
from functools import partial
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_mlx as WM  # noqa: E402

ROOT = WM.ROOT
ICL_SC = ROOT / "results/program_b/wm_gso/mlx_icl/scenes"
KDIR = WM.KDIR
NO, NK, NBASE = WM.NO, WM.NK, WM.NBASE
D1, D2, U = WM.D1, WM.D2, WM.U
TABLE_Z, TOPPLE_DEG, W_MOVE = WM.TABLE_Z, WM.TOPPLE_DEG, WM.W_MOVE

K_CTX = 8
CLIP_DIM = 40
P_DROP = 0.15


# ------------------------------------------------------------------------------------------------ Numpy body-frame clip math
def _quat_to_mat_np(q):
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _quat_rel_rotvec_np(q0, q1):
    """Exact body-frame rotation vector of q0^{-1} * q1, shape (..., 3) in radians."""
    q0 = q0 / np.maximum(np.linalg.norm(q0, axis=-1, keepdims=True), 1e-8)
    q1 = q1 / np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-8)
    # q0_conj = [w, -x, -y, -z]
    aw, ax, ay, az = q0[..., 0], -q0[..., 1], -q0[..., 2], -q0[..., 3]
    bw, bx, by, bz = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    dw = aw * bw - ax * bx - ay * by - az * bz
    dx = aw * bx + ax * bw + ay * bz - az * by
    dy = aw * by - ax * bz + ay * bw + az * bx
    dz = aw * bz + ax * by - ay * bx + az * bw
    sgn = np.where(dw < 0.0, -1.0, 1.0)
    dw, dx, dy, dz = dw * sgn, dx * sgn, dy * sgn, dz * sgn
    v = np.stack([dx, dy, dz], axis=-1)
    vn = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(vn, np.maximum(dw[..., None], 1e-8))
    return v * (ang / np.maximum(vn, 1e-8))


def extract_ep_clips(s_ep, ex):
    """Extract purely kinematic 0.4 s (4-cmd) body-frame contact clips per object from one episode s_ep (T, D2).
    Returns list of length NO, each an array (M_i, CLIP_DIM) float32 where object i moved >1.5 mm or rotated >1.5 deg."""
    T = len(s_ep)
    out = [np.zeros((0, CLIP_DIM), dtype=np.float32) for _ in range(NO)]
    if T < 5:
        return out
    idx = np.arange(0, T - 4, 2)
    s0, s1, s2 = s_ep[idx], s_ep[idx + 2], s_ep[idx + 4]
    M = len(idx)
    o0 = s0[:, :NO * 13].reshape(M, NO, 13)
    o2 = s2[:, :NO * 13].reshape(M, NO, 13)
    p0, q0, lv0, av0 = o0[..., :3], o0[..., 3:7], o0[..., 7:10], o0[..., 10:13]
    p2, q2, lv2, av2 = o2[..., :3], o2[..., 3:7], o2[..., 7:10], o2[..., 10:13]

    dp = np.linalg.norm(p2 - p0, axis=-1)                                   # (M, NO)
    rv = _quat_rel_rotvec_np(q0, q2)                                        # (M, NO, 3) body-frame rotvec (rad)
    ang_deg = np.degrees(np.linalg.norm(rv, axis=-1))                       # (M, NO)
    moved = ((dp > 0.0015) | (ang_deg > 1.5)) & ex[None, :]                 # (M, NO)
    if not moved.any():
        return out

    R0 = _quat_to_mat_np(q0)                                                # (M, NO, 3, 3)
    hp0, hp1, hp2 = s0[:, D1:D1 + 3], s1[:, D1:D1 + 3], s2[:, D1:D1 + 3]
    fg0, fg2 = s0[:, D1 + 10:D1 + 11], s2[:, D1 + 10:D1 + 11]

    # Pairwise distances between objects at t0
    dd = np.linalg.norm(p0[:, :, None, :] - p0[:, None, :, :], axis=-1)     # (M, NO, NO)
    bad = (~ex[None, None, :]) | np.eye(NO, dtype=bool)[None, :, :]
    dd = np.where(bad, 10.0, dd)
    nb_j = np.argmin(dd, axis=-1)                                           # (M, NO)
    nb_d = np.min(dd, axis=-1)                                              # (M, NO)

    for i in range(NO):
        if not ex[i]:
            continue
        mi = np.nonzero(moved[:, i])[0]
        if len(mi) == 0:
            continue
        RiT = np.swapaxes(R0[mi, i], -1, -2)                                # (K, 3, 3)
        rot = lambda v: np.einsum("kij,kj->ki", RiT, v)
        pi0, pi2 = p0[mi, i], p2[mi, i]
        g_loc = RiT[:, :, 2]                                                # R0^T @ e_z (3)
        lv0_l = rot(lv0[mi, i]) / 0.1
        av0_l = rot(av0[mi, i]) / 2.0
        h0_l = rot(hp0[mi] - pi0) / 0.1
        h1_l = rot(hp1[mi] - pi0) / 0.1
        h2_l = rot(hp2[mi] - pi0) / 0.1
        dh = np.minimum(np.minimum(np.linalg.norm(hp0[mi] - pi0, axis=-1),
                                   np.linalg.norm(hp1[mi] - pi0, axis=-1)),
                        np.linalg.norm(hp2[mi] - pi0, axis=-1))[:, None] / 0.05
        # Nearest neighbour in body frame
        nj = nb_j[mi, i]
        pnb0 = p0[mi, nj]
        pnb2 = p2[mi, nj]
        has_nb = (nb_d[mi, i] < 5.0).astype(np.float32)[:, None]
        nb_rel = rot(pnb0 - pi0) / 0.05 * has_nb
        nb_dist = np.clip(nb_d[mi, i:i + 1] / 0.05, 0.0, 5.0)
        nb_mv = rot(pnb2 - pnb0) / 0.01 * has_nb
        # Observed 0.4s physical outcome in body frame
        dp_l = rot(pi2 - pi0) / 0.01
        dr_l = rv[mi, i] / 0.1
        dlv_l = rot(lv2[mi, i] - lv0[mi, i]) / 0.1
        dav_l = rot(av2[mi, i] - av0[mi, i]) / 2.0

        tok = np.concatenate([
            g_loc, lv0_l, av0_l,                                            # 9
            h0_l, h1_l, h2_l, dh, fg0[mi] / 0.04, fg2[mi] / 0.04,          # 12
            nb_rel, nb_dist, nb_mv,                                         # 7
            dp_l, dr_l, dlv_l, dav_l,                                       # 12
        ], axis=-1)                                                         # 40
        out[i] = np.clip(tok, -10.0, 10.0).astype(np.float32)
    return out


# ------------------------------------------------------------------------------------------------ ICL Dataset Loader
class ICLData:
    """Loads multi-physics ICL instances (train: g000-g059 x 3 draws; test: g080-g099 x 3 draws).
    Supports strictly episode-disjoint context sampling + purely kinematic regime-balanced query batches."""

    def __init__(self, sc_dir=ICL_SC, split="train", use_true_phys=False):
        fs = sorted(p for p in Path(sc_dir).glob("*_d*.npz") if not p.name.endswith(".tmp.npz"))
        assert fs, f"No ICL scenes found in {sc_dir}"
        if split == "train":
            fs = [f for f in fs if int(f.stem.split("_d")[0][1:]) < 60]
        elif split == "test":
            fs = [f for f in fs if int(f.stem.split("_d")[0][1:]) >= 80]
        else:
            raise ValueError(split)
        self.split = split
        self.use_true_phys = use_true_phys
        self.names = [f.stem for f in fs]
        self.bases = [n.split("_d")[0] for n in self.names]
        self.draws = [int(n.split("_d")[1]) for n in self.names]

        S, A, ST_true, ST_nom, DR, KP = [], [], [], [], [], []
        BX, BU, BSC, BEP = [], [], [], []
        pw = []
        self.ep_clips = []       # [inst][ep 0..2][obj 0..7] -> (M, 40)
        self.probe_clips = []    # [inst][obj 0..7] -> (M, 40)
        so = ao = 0
        for j, f in enumerate(fs):
            d = np.load(f)
            st_t = d["static"].astype(np.float32)
            st_n = d["static_nom"].astype(np.float32)
            ex = st_t[:, 12] > 0.5
            ST_true.append(st_t)
            ST_nom.append(st_n)
            DR.append(d["draw"].astype(np.float32))
            kp = np.load(KDIR / f"{self.bases[j]}.npz")["kpts"].astype(np.float32)
            KP.append(kp * ex[:, None, None])

            s_all = d["s"].astype(np.float32)
            a_all = d["a"].astype(np.float32)
            ep_st = d["ep_start"]
            seeds = d["seed"]
            seed_to_ep = {int(sd): e for e, sd in enumerate(seeds)}

            # Extract per-episode contact clips + play windows tagged by episode e
            inst_ep_clips = []
            for e in range(len(ep_st) - 1):
                n = int(ep_st[e + 1] - ep_st[e])
                s_loc0 = int(ep_st[e]) + e
                s_ep = s_all[s_loc0:s_loc0 + n + 1]
                inst_ep_clips.append(extract_ep_clips(s_ep, ex))
                s0 = so + s_loc0
                a0 = ao + int(ep_st[e])
                pw += [(s0 + c, a0 + c, j, e) for c in range(0, n - 2 * U + 1, 2)]
            self.ep_clips.append(inst_ep_clips)
            self.probe_clips.append(extract_ep_clips(d["ps"].astype(np.float32), ex))

            S.append(s_all)
            A.append(a_all)
            so += len(s_all)
            ao += len(a_all)
            if "X" in d.files and len(d["X"]):
                BX.append(d["X"].astype(np.float32))
                BU.append(d["U"].astype(np.float32))
                BSC.append(np.full(len(d["X"]), j, np.int32))
                BEP.append(np.array([seed_to_ep.get(int(sd), 0) for sd in d["scene"]], np.int32))

        self.S = np.concatenate(S, axis=0)
        self.A = np.concatenate(A, axis=0)
        self.ST_true = np.stack(ST_true, axis=0)
        self.ST_nom = np.stack(ST_nom, axis=0)
        self.ST = self.ST_true if use_true_phys else self.ST_nom
        self.DR = np.stack(DR, axis=0)
        self.KP = np.stack(KP, axis=0)
        self.pw = np.array(pw, dtype=np.int32)          # (N_p, 4): s0, a0, inst, ep
        self.BX = np.concatenate(BX, axis=0) if BX else np.zeros((0, 11, D2), np.float32)
        self.BU = np.concatenate(BU, axis=0) if BU else np.zeros((0, 20, 4), np.float32)
        self.BSC = np.concatenate(BSC, axis=0) if BSC else np.zeros(0, np.int32)
        self.BEP = np.concatenate(BEP, axis=0) if BEP else np.zeros(0, np.int32)

        # Pre-merge per-(inst, held_out_ep, obj) disjoint context clip pools for fast O(1) batch sampling
        self.pool_full = {}      # (j, hold_ep) -> list of NO arrays (M, 40) from (eps != hold_ep) + probe
        self.pool_task = {}      # (j, hold_ep) -> list of NO arrays (M, 40) from (eps != hold_ep) ONLY
        for j in range(len(self.names)):
            ne = len(self.ep_clips[j])
            for he in range(ne):
                pf, pt = [], []
                for i in range(NO):
                    parts_t = [self.ep_clips[j][e][i] for e in range(ne) if e != he and len(self.ep_clips[j][e][i])]
                    parts_f = parts_t + ([self.probe_clips[j][i]] if len(self.probe_clips[j][i]) else [])
                    pt.append(np.concatenate(parts_t, axis=0) if parts_t else np.zeros((0, CLIP_DIM), np.float32))
                    pf.append(np.concatenate(parts_f, axis=0) if parts_f else np.zeros((0, CLIP_DIM), np.float32))
                self.pool_full[(j, he)] = pf
                self.pool_task[(j, he)] = pt

        # Purely kinematic regime indices for training (ZERO failure taxonomy!)
        if split == "train":
            ps0, psc = self.pw[:, 0], self.pw[:, 2]
            po0 = self.S[ps0, :NO * 13].reshape(-1, NO, 13)
            po1 = self.S[ps0 + 2 * U, :NO * 13].reshape(-1, NO, 13)
            pex = self.ST[psc, :, 12] > 0.5
            pdp = np.linalg.norm(po1[..., :3] - po0[..., :3], axis=-1)
            pang = 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(po0[..., 3:7] * po1[..., 3:7], axis=-1)), 0.0, 1.0)))
            p_nmv = (((pdp > 0.002) | (pang > 2.0)) & pex).sum(1)
            self.pw_active = np.nonzero(p_nmv >= 1)[0].astype(np.int32)
            self.pw_rich = np.nonzero((p_nmv >= 2) | ((pang > 5.0) & pex).any(1))[0].astype(np.int32)

            bex = self.ST[self.BSC, :, 12] > 0.5
            rich_pairs = []
            for tb in range(self.BX.shape[1] - U):
                ba = self.BX[:, tb, :NO * 13].reshape(-1, NO, 13)
                bb = self.BX[:, tb + U, :NO * 13].reshape(-1, NO, 13)
                bdp = np.linalg.norm(bb[..., :3] - ba[..., :3], axis=-1)
                bang = 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(ba[..., 3:7] * bb[..., 3:7], axis=-1)), 0.0, 1.0)))
                bnmv = (((bdp > 0.002) | (bang > 2.0)) & bex).sum(1)
                idx = np.nonzero((bnmv >= 2) | ((bang > 5.0) & bex).any(1))[0].astype(np.int32)
                if len(idx):
                    rich_pairs.append(np.stack([idx, np.full(len(idx), tb, np.int32)], axis=1))
            self.b_rich = np.concatenate(rich_pairs, axis=0) if rich_pairs else np.zeros((0, 2), np.int32)

    def gather_ctx(self, rng, inst_ids, hold_eps, mode="full", drop_prob=0.0):
        """Sample (B, NO, K_CTX, CLIP_DIM) clips + (B, NO, K_CTX) bool mask strictly disjoint from hold_eps."""
        B = len(inst_ids)
        clips = np.zeros((B, NO, K_CTX, CLIP_DIM), dtype=np.float32)
        mask = np.zeros((B, NO, K_CTX), dtype=bool)
        if mode == "empty":
            return clips, mask
        table = self.pool_full if mode == "full" else self.pool_task
        drop = (rng.random(B) < drop_prob) if drop_prob > 0.0 else np.zeros(B, dtype=bool)
        for b in range(B):
            if drop[b]:
                continue
            pool = table[(int(inst_ids[b]), int(hold_eps[b]))]
            for i in range(NO):
                arr = pool[i]
                m = len(arr)
                if m == 0:
                    continue
                if m <= K_CTX:
                    clips[b, i, :m] = arr
                    mask[b, i, :m] = True
                else:
                    sel = rng.choice(m, K_CTX, replace=False)
                    clips[b, i] = arr[sel]
                    mask[b, i] = True
        return clips, mask

    def sample_batch(self, rng, need_ctx=True, drop_prob=P_DROP):
        """Purely kinematic regime-balanced batch (80 play + 48 bundle = 128; ZERO failure taxonomy)."""
        ip_u = rng.integers(len(self.pw), size=16)
        ip_a = self.pw_active[rng.integers(len(self.pw_active), size=32)]
        ip_r = self.pw_rich[rng.integers(len(self.pw_rich), size=32)]
        ip = np.concatenate([ip_u, ip_a, ip_r], axis=0)
        p = self.pw[ip]
        s0, a0, sc_p, ep_p = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        xp = self.S[s0]
        cmp = np.stack([self.A[a0 + j] for j in range(2 * U)], axis=1)
        tgp = np.stack([self.S[s0 + 2 * (j + 1)] for j in range(U)], axis=1)

        ib_u = rng.integers(len(self.BX), size=16)
        tb_u = rng.integers(0, self.BX.shape[1] - U, size=16)
        ir = self.b_rich[rng.integers(len(self.b_rich), size=32)]
        ib = np.concatenate([ib_u, ir[:, 0]], axis=0)
        tb = np.concatenate([tb_u, ir[:, 1]], axis=0)
        xb = self.BX[ib, tb]
        cmb = np.stack([self.BU[ib, 2 * tb + j] for j in range(2 * U)], axis=1)
        tgb = np.stack([self.BX[ib, tb + 1 + j] for j in range(U)], axis=1)
        sc_b, ep_b = self.BSC[ib], self.BEP[ib]

        sc_all = np.concatenate([sc_p, sc_b], axis=0)
        ep_all = np.concatenate([ep_p, ep_b], axis=0)
        x = np.concatenate([xp, xb], axis=0)
        cm = np.concatenate([cmp, cmb], axis=0)
        tg = np.concatenate([tgp, tgb], axis=0)
        st = self.ST[sc_all]
        kp = self.KP[sc_all]

        B = len(x)
        o_init = x[:, :NO * 13].reshape(B, NO, 13).copy()
        xo = x[:, :NO * 13].reshape(B, NO, 13)
        xo[..., :3] += rng.normal(0.0, 0.0005, xo[..., :3].shape).astype(np.float32)
        xo[..., 7:13] += rng.normal(0.0, 0.01, xo[..., 7:13].shape).astype(np.float32)
        x[:, D1:D1 + 3] += rng.normal(0.0, 0.0005, (B, 3)).astype(np.float32)
        x[:, D1 + 7:D1 + 10] += rng.normal(0.0, 0.01, (B, 3)).astype(np.float32)

        o_end = tg[:, -1, :NO * 13].reshape(B, NO, 13)
        dp = np.linalg.norm(o_end[..., :3] - o_init[..., :3], axis=-1)
        dt = np.abs(WM._tilt_np(o_end) - WM._tilt_np(o_init))
        moved = ((dp > 0.002) | (dt > 2.0)).astype(np.float32)
        wobj = (1.0 + (W_MOVE - 1.0) * moved) * (st[..., 12] > 0.5).astype(np.float32)
        wobj = wobj / np.maximum(wobj.sum(axis=1, keepdims=True), 1.0)

        if need_ctx:
            # Mix full (task+probe, 70%) and task-only (30%) so model works with or without probe!
            mode = "full" if rng.random() < 0.7 else "task"
            clips, cmask = self.gather_ctx(rng, sc_all, ep_all, mode=mode, drop_prob=drop_prob)
        else:
            clips = np.zeros((B, NO, K_CTX, CLIP_DIM), dtype=np.float32)
            cmask = np.zeros((B, NO, K_CTX), dtype=bool)
        return (mx.array(x), mx.array(cm), mx.array(tg), mx.array(st), mx.array(kp),
                mx.array(wobj), mx.array(clips), mx.array(cmask))


# ------------------------------------------------------------------------------------------------ Unfrozen ICL Model
def _query_cause_body_frame(x, st, cmd2):
    """Exact 28-dim body-frame 'cause' vector matching clips[..., :28] so cross-attention can directly match
    the current push direction/height/neighbour against past contact clips in object i's own body frame."""
    x = mx.stop_gradient(x)
    B = x.shape[0]
    o = x[:, :NO * 13].reshape(B, NO, 13)
    ex = st[..., 12] > 0.5
    p0, q0, lv0, av0 = o[..., :3], o[..., 3:7], o[..., 7:10], o[..., 10:13]
    R0 = WM.quat_to_mat(q0)                                                 # (B, NO, 3, 3)
    RiT = R0.swapaxes(-1, -2)                                               # (B, NO, 3, 3)
    rot = lambda v: mx.einsum("bnij,bnj->bni", RiT, v)

    g_loc = RiT[..., :, 2]                                                  # R0^T @ e_z (B, NO, 3)
    lv0_l = rot(lv0) / 0.1
    av0_l = rot(av0) / 2.0

    hp0 = x[:, D1:D1 + 3]
    hp1 = cmd2[:, 0, :3]
    hp2 = cmd2[:, 1, :3]
    fg0 = x[:, D1 + 10:D1 + 11]
    fg1 = mx.where(cmd2[:, 0:1, 3] > 0.9, mx.maximum(fg0 - 0.015, 0.0),
                   mx.where(cmd2[:, 0:1, 3] < -0.9, mx.minimum(fg0 + 0.015, 0.08), fg0))
    fg2 = mx.where(cmd2[:, 1:2, 3] > 0.9, mx.maximum(fg1 - 0.015, 0.0),
                   mx.where(cmd2[:, 1:2, 3] < -0.9, mx.minimum(fg1 + 0.015, 0.08), fg1))
    h0_l = rot(hp0[:, None, :] - p0) / 0.1
    h1_l = rot(hp1[:, None, :] - p0) / 0.1
    h2_l = rot(hp2[:, None, :] - p0) / 0.1
    d0 = mx.sqrt(mx.sum((hp0[:, None, :] - p0) ** 2, axis=-1) + 1e-10)
    d1 = mx.sqrt(mx.sum((hp1[:, None, :] - p0) ** 2, axis=-1) + 1e-10)
    d2 = mx.sqrt(mx.sum((hp2[:, None, :] - p0) ** 2, axis=-1) + 1e-10)
    dh = mx.minimum(mx.minimum(d0, d1), d2)[..., None] / 0.05
    fg0_b = mx.broadcast_to((fg0 / 0.04)[:, None, :], (B, NO, 1))
    fg2_b = mx.broadcast_to((fg2 / 0.04)[:, None, :], (B, NO, 1))

    # Nearest neighbour in body frame (using current velocity * 0.4s as expected motion proxy)
    diff_oo = p0[:, :, None, :] - p0[:, None, :, :]
    dd = mx.sqrt(mx.sum(diff_oo * diff_oo, axis=-1) + 1e-10)
    bad = (~ex[:, None, :]) | mx.eye(NO, dtype=mx.bool_)[None, :, :]
    dd_m = mx.where(bad, 10.0, dd)
    nb_j = mx.argmin(dd_m, axis=-1)                                         # (B, NO)
    nb_d = mx.min(dd_m, axis=-1)                                            # (B, NO)
    pnb = mx.take_along_axis(p0, nb_j[:, :, None], axis=1)
    vnb = mx.take_along_axis(lv0, nb_j[:, :, None], axis=1)
    has_nb = (nb_d < 5.0).astype(mx.float32)[..., None]
    nb_rel = rot(pnb - p0) / 0.05 * has_nb
    nb_dist = mx.clip(nb_d[..., None] / 0.05, 0.0, 5.0)
    nb_mv = rot(vnb * 0.4) / 0.01 * has_nb

    q_cause = mx.concatenate([
        g_loc, lv0_l, av0_l,                                                # 9
        h0_l, h1_l, h2_l, dh, fg0_b, fg2_b,                                 # 12
        nb_rel, nb_dist, nb_mv,                                             # 7
    ], axis=-1)                                                             # 28
    return mx.clip(q_cause, -10.0, 10.0) * ex.astype(mx.float32)[..., None]


class ICLExtKptWM(nn.Module):
    """Unfrozen ExtKptWM(use_aa=True) + per-object body-frame contact-clip 4-head cross-attention.
    When q_cond=True (Track 2b), cross-attention queries contact clips at each step using the current body-frame
    push/contact vector + object token (direct cause->effect matching)."""

    def __init__(self, d=128, layers=4, use_ctx=True, q_cond=False, zero_gate=False, use_flow=False):
        super().__init__()
        self.d = d
        self.use_ctx = use_ctx
        self.q_cond = q_cond
        self.zero_gate = zero_gate
        self.use_flow = use_flow
        self.trunk = WM.ExtKptWM(d=d, layers=layers, use_aa=True)
        if use_flow:
            self.flow_head = WM.ResidualFlowHead(d=d)
        if use_ctx:
            self.c1 = nn.Linear(CLIP_DIM, d)
            self.c2 = nn.Linear(d, d)
            self.cn = nn.LayerNorm(d)
            self.null_tok = mx.zeros((1, 1, 1, d))
            # Key encoder emphasizes the 28-dim body-frame cause when q_cond=True
            self.k_cause = nn.Linear(28, d) if q_cond else None
            self.q_proj = nn.Linear(d + 28 if q_cond else 64, d)
            self.k_proj = nn.Linear(d, d)
            self.v_proj = nn.Linear(d, d)
            self.o_proj = nn.Linear(d, d)
            self.f1 = nn.Linear(d, d)
            self.f2 = nn.Linear(d, d)
            # Zero-init final residual projection so step 0 starts cleanly at trunk behaviour
            self.f2.weight = mx.zeros_like(self.f2.weight)
            self.f2.bias = mx.zeros_like(self.f2.bias)
            self.heads = 4
            self.scale = (d // 4) ** -0.5

    def encode_ctx(self, clips, cmask, shape_code, st):
        """If q_cond=False: returns static ctx_emb (B, NO, d).
        If q_cond=True: pre-encodes clip K, V, mask once per rollout -> tuple (K_h, V_h, mb, static_pool)."""
        B = clips.shape[0]
        if not self.use_ctx:
            return mx.zeros((B, NO, self.d), dtype=mx.float32)
        hc = self.cn(self.c2(nn.gelu(self.c1(clips))))                                 # (B, NO, K, d)
        null = mx.broadcast_to(self.null_tok, (B, NO, 1, self.d))
        kv = mx.concatenate([null, hc], axis=2)                                        # (B, NO, K+1, d)
        BN = B * NO
        valid = mx.concatenate([mx.ones((B, NO, 1), dtype=mx.bool_), cmask], axis=2)   # (B, NO, K+1)
        mb = mx.where(valid.reshape(BN, 1, 1, K_CTX + 1), 0.0, -1e9)
        if self.q_cond:
            kc = nn.gelu(self.k_cause(clips[..., :28]))                                # (B, NO, K, d) body-frame cause
            k_in = mx.concatenate([null, hc + kc], axis=2)
            k = self.k_proj(k_in).reshape(BN, K_CTX + 1, self.heads, self.d // self.heads).transpose(0, 2, 1, 3)
            v = self.v_proj(kv).reshape(BN, K_CTX + 1, self.heads, self.d // self.heads).transpose(0, 2, 1, 3)
            # Also return masked mean of encoded clips for post-hoc ridge probe inspection
            mf = cmask.astype(mx.float32)[..., None]
            pool = (mx.sum(hc * mf, axis=2) / mx.maximum(mx.sum(mf, axis=2), 1.0)) * st[..., 12:13]
            return (k, v, mb, pool)
        q = self.q_proj(shape_code).reshape(BN, 1, self.heads, self.d // self.heads).transpose(0, 2, 1, 3)
        k = self.k_proj(kv).reshape(BN, K_CTX + 1, self.heads, self.d // self.heads).transpose(0, 2, 1, 3)
        v = self.v_proj(kv).reshape(BN, K_CTX + 1, self.heads, self.d // self.heads).transpose(0, 2, 1, 3)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mb)
        y = y.transpose(0, 2, 1, 3).reshape(B, NO, self.d)
        y = self.o_proj(y)
        z = self.f2(nn.gelu(self.f1(y))) * st[..., 12:13]
        if self.zero_gate:
            has_ctx = mx.any(cmask, axis=-1, keepdims=True).astype(mx.float32)
            z = z * has_ctx
        return z

    def _backbone(self, x, st, cmd2, kpts, shape_code, ctx_emb):
        tr = self.trunk
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        tg, grip = x[:, NO * 13:NO * 13 + 3], x[:, NO * 13 + 3:NO * 13 + 4]
        hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]
        C = tr.C

        obj_c, edge_ij = WM.swept_contact_features(x, st, kpts, cmd2)
        phys = mx.concatenate([st[..., 6:9] / 0.02, st[..., 9:10] / 0.05, st[..., 11:13]], axis=-1)
        rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).reshape(B, NO, 6)
        tok = mx.concatenate([
            (o[..., :3] - hp[:, None]) / 0.05,
            (o[..., :3] - tg[:, None]) / 0.05,
            (o[..., :3] - C) / 0.2,
            WM.rot6_from_quat(o[..., 3:7]),
            o[..., 7:10] / 0.1,
            o[..., 10:13] / 2.0,
            phys,
            rel,
            obj_c,
            shape_code,
        ], axis=-1)
        rob = mx.concatenate([
            (tg - C) / 0.2, (hp - C) / 0.2, WM.rot6_from_quat(hq), hv / 0.1, fg / 0.04, grip,
            ((cmd2[..., :3] - tg[:, None]) / 0.04).reshape(B, 6),
            ((cmd2[..., :3] - hp[:, None]) / 0.04).reshape(B, 6),
            cmd2[..., 3],
        ], axis=-1)
        ho_base = tr.eo2(nn.gelu(tr.eo1(tok)))
        if self.q_cond and self.use_ctx:
            k_h, v_h, mb, _ = ctx_emb
            q_cause = _query_cause_body_frame(x, st, cmd2)                          # (B, NO, 28)
            q_in = mx.concatenate([ho_base, q_cause], axis=-1)                      # (B, NO, d+28)
            q = self.q_proj(q_in).reshape(B * NO, 1, self.heads, self.d // self.heads).transpose(0, 2, 1, 3)
            y = mx.fast.scaled_dot_product_attention(q, k_h, v_h, scale=self.scale, mask=mb)
            y = y.transpose(0, 2, 1, 3).reshape(B, NO, self.d)
            ctx_step = self.f2(nn.gelu(self.f1(self.o_proj(y)))) * st[..., 12:13]
            ho = ho_base + ctx_step
        else:
            ho = ho_base + ctx_emb
        hr = tr.er2(nn.gelu(tr.er1(rob)))
        h = mx.concatenate([hr[:, None, :], ho], axis=1)

        eb = tr.eb2(nn.gelu(tr.eb1(edge_ij))).transpose(0, 3, 1, 2)
        zeros_row = mx.zeros((B, 4, 1, NO), dtype=eb.dtype)
        zeros_col = mx.zeros((B, 4, NO + 1, 1), dtype=eb.dtype)
        bias = mx.concatenate([zeros_col, mx.concatenate([zeros_row, eb], axis=2)], axis=3)
        pad = mx.concatenate([mx.zeros((B, 1), dtype=mx.bool_), st[..., 12] < 0.5], axis=1)
        bias = mx.where(pad[:, None, None, :], -1e9, bias)
        obj_pad = st[..., 12] < 0.5
        obj_bias = mx.where(obj_pad[:, None, None, :], -1e9, eb)

        for blk in tr.blocks:
            h = blk(h, bias)
        h_obj = h[:, 1:]
        out = tr.ho2(nn.gelu(tr.ho1(h_obj)))
        oh = tr.hh2(nn.gelu(tr.hh1(h[:, 0])))
        return out, oh, h_obj, obj_bias

    def _apply_step(self, x, st, cmd2, out, oh):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        pos = o[..., :3] + out[..., 0:3] * 0.01
        q = WM.quat_mul(WM.aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7])
        q = q / mx.maximum(mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)), 1e-8)
        q = mx.where(q[..., :1] < 0.0, -q, q)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0
        ex = st[..., 12:13]
        o2 = mx.concatenate([pos, q, lv, av], axis=-1) * ex + o * (1.0 - ex)

        hp2 = hp + oh[:, 0:3] * 0.01
        hq2 = WM.quat_mul(WM.aa_to_quat(oh[:, 3:6] * 0.1), hq)
        hq2 = hq2 / mx.maximum(mx.sqrt(mx.sum(hq2 * hq2, axis=-1, keepdims=True)), 1e-8)
        hq2 = mx.where(hq2[:, :1] < 0.0, -hq2, hq2)
        hv2 = oh[:, 6:9] * 0.1
        fg2 = mx.clip(fg + oh[:, 9:10] * 0.01, 0.0, 0.085)
        return mx.concatenate([o2.reshape(B, NO * 13), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, hv2, fg2], axis=1)

    def step(self, x, st, cmd2, kpts, shape_code, ctx_emb, sample_flow=False, n_flow_steps=4, r_init=None, temp=0.5):
        out_det, oh, h_obj, obj_bias = self._backbone(x, st, cmd2, kpts, shape_code, ctx_emb)
        if sample_flow and self.use_flow:
            ex = st[..., 12:13]
            r = self.flow_head.sample_residual(h_obj, out_det, obj_bias, ex, n_steps=n_flow_steps, r_init=r_init, temp=temp)
            out = out_det + r
        else:
            out = out_det
        return self._apply_step(x, st, cmd2, out, oh)

    def step_with_aux(self, x, st, cmd2, kpts, shape_code, ctx_emb):
        out_det, oh, h_obj, obj_bias = self._backbone(x, st, cmd2, kpts, shape_code, ctx_emb)
        x_next = self._apply_step(x, st, cmd2, out_det, oh)
        return x_next, out_det, h_obj, obj_bias


def build_arm(arm):
    if arm in ("nom_noctx", "oracle_true"):
        return ICLExtKptWM(d=128, layers=4, use_ctx=False)
    if arm == "icl_extkpt":
        return ICLExtKptWM(d=128, layers=4, use_ctx=True, q_cond=False)
    if arm == "icl_qcond":
        return ICLExtKptWM(d=128, layers=4, use_ctx=True, q_cond=True)
    if arm == "icl_flow_corr":
        return ICLExtKptWM(d=128, layers=4, use_ctx=True, q_cond=False, zero_gate=True, use_flow=True)
    raise ValueError(f"unknown arm: {arm}")


# ------------------------------------------------------------------------------------------------ Training
def train(arm, out_path, steps, every=0, sc_dir=ICL_SC):
    mx.random.seed(0)
    rng = np.random.default_rng(0)
    use_true = (arm == "oracle_true")
    use_ctx = arm in ("icl_extkpt", "icl_qcond", "icl_flow_corr")
    use_flow = (arm == "icl_flow_corr")
    drop_prob = 0.35 if arm == "icl_flow_corr" else P_DROP
    D = ICLData(sc_dir, split="train", use_true_phys=use_true)
    model = build_arm(arm)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in nn.utils.tree_flatten(model.parameters()))
    print(f"wm_icl_mlx train arm={arm} inst={len(D.names)} play_win={len(D.pw)} bundle_win={len(D.BX)} "
          f"pw_act={len(D.pw_active)} pw_rich={len(D.pw_rich)} b_rich={len(D.b_rich)} "
          f"params={n_params:,} steps={steps} use_true={use_true} use_ctx={use_ctx} use_flow={use_flow} p_drop={drop_prob}", flush=True)

    schedule = optim.cosine_decay(3e-4, max(steps, 1))
    opt = optim.AdamW(learning_rate=schedule, weight_decay=1e-4)

    if use_flow:
        def loss_fn(model, x, cm, tg, st, kp, wobj, clips, cmask, tau_all, r0_all):
            ex = st[..., 12]
            ex_norm = ex / mx.maximum(mx.sum(ex, axis=1, keepdims=True), 1.0)
            ex_1 = st[..., 12:13]
            sc = model.trunk.encode_shape(kp, st)
            ctx = model.encode_ctx(clips, cmask, sc, st)
            lo = mx.array(0.0)
            lh = mx.array(0.0)
            lfm = mx.array(0.0)
            for u in range(U):
                x_prev = x
                x, out_det, h_obj, obj_bias = model.step_with_aux(x_prev, st, cm[:, 2 * u:2 * u + 2], kp, sc, ctx)
                wu = 1.0 if u == 0 else 0.5
                lo = lo + mx.mean(mx.sum(WM.state_err_per_obj(x, tg[:, u]) * wobj, axis=1)) * wu
                lh = lh + mx.mean(WM.hand_err(x, tg[:, u])) * wu
                r1 = mx.clip(mx.stop_gradient(WM.target_delta_norm(x_prev, tg[:, u]) - out_det), -15.0, 15.0) * ex_1
                tau = tau_all[u]
                r0 = r0_all[u] * ex_1
                r_tau = (1.0 - tau) * r0 + tau * r1
                r1_hat = model.flow_head(r_tau, tau, mx.stop_gradient(h_obj), mx.stop_gradient(out_det), mx.stop_gradient(obj_bias), ex_1)
                fm_per_obj = mx.sum(((r1_hat - r1) ** 2) * WM.FM_WEIGHTS[None, None, :], axis=-1)
                lfm = lfm + mx.mean(mx.sum(fm_per_obj * ex_norm, axis=1)) * wu
            return lo + lh + WM.FM_LAMBDA * lfm, (lo, lh, lfm)

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, cm, tg, st, kp, wobj, clips, cmask, tau_all, r0_all):
            (loss, (lo, lh, lfm)), grads = loss_and_grad(model, x, cm, tg, st, kp, wobj, clips, cmask, tau_all, r0_all)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            return loss, lo, lh, lfm
    else:
        def loss_fn(model, x, cm, tg, st, kp, wobj, clips, cmask):
            sc = model.trunk.encode_shape(kp, st)
            ctx = model.encode_ctx(clips, cmask, sc, st)
            lo = mx.array(0.0)
            lh = mx.array(0.0)
            for u in range(U):
                x = model.step(x, st, cm[:, 2 * u:2 * u + 2], kp, sc, ctx)
                wu = 1.0 if u == 0 else 0.5
                lo = lo + mx.mean(mx.sum(WM.state_err_per_obj(x, tg[:, u]) * wobj, axis=1)) * wu
                lh = lh + mx.mean(WM.hand_err(x, tg[:, u])) * wu
            return lo + lh, (lo, lh)

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, cm, tg, st, kp, wobj, clips, cmask):
            (loss, (lo, lh)), grads = loss_and_grad(model, x, cm, tg, st, kp, wobj, clips, cmask)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            return loss, lo, lh

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(steps):
        batch = D.sample_batch(rng, need_ctx=use_ctx, drop_prob=drop_prob)
        if use_flow:
            B_cur = batch[0].shape[0]
            z_tau = rng.normal(0.0, 1.0, (1, B_cur, 1, 1)).astype(np.float32)
            tau_all = mx.array(np.broadcast_to(1.0 / (1.0 + np.exp(-z_tau)), (U, B_cur, 1, 1)).copy().astype(np.float32))
            r0_one = rng.normal(0.0, 1.0, (1, B_cur, NO, 12)).astype(np.float32)
            r0_all = mx.array(np.broadcast_to(r0_one, (U, B_cur, NO, 12)).copy().astype(np.float32))
            loss, lo, lh, lfm = step(*batch, tau_all, r0_all)
            mx.eval(loss, lo, lh, lfm, state)
        else:
            loss, lo, lh = step(*batch)
            lfm = mx.array(0.0)
            mx.eval(loss, lo, lh, state)
        if it % 1000 == 0 or it == steps - 1:
            el = time.time() - t0
            ms = 1000.0 * el / max(it + 1, 1)
            extra = f" fm={float(lfm):.3f}" if use_flow else ""
            print(f"step {it:5d}/{steps} loss={float(loss):.3f} obj={float(lo):.3f} hand={float(lh):.3f}{extra} "
                  f"ms/step={ms:.1f} wall_s={el:.0f}", flush=True)
        if every and (it + 1) % every == 0 and it + 1 < steps:
            ck = str(Path(out_path).with_name(f"{Path(out_path).stem}_s{it + 1}.safetensors"))
            model.save_weights(ck)
            ck_json = str(Path(out_path).with_name(f"eval_{Path(out_path).stem}_s{it + 1}.json"))
            print(f"CK {it + 1} {ck}", flush=True)
            eval_icl(arm, ck, ck_json, sc_dir=sc_dir)
    model.save_weights(str(out_path))
    print(f"SAVED {out_path} wall_s={time.time() - t0:.1f}", flush=True)
    eval_icl(arm, out_path, str(Path(out_path).with_name(f"eval_{Path(out_path).stem}.json")), sc_dir=sc_dir)


# ------------------------------------------------------------------------------------------------ Airtight Unseen-Layout Eval
def _ridge_probe(model, D_tr, D_te):
    """Post-hoc frozen ridge probe: fit on 180 train instances' ctx_emb -> evaluate R^2 on 60 unseen test instances."""
    def collect(D, seed):
        rng = np.random.default_rng(seed)
        N = len(D.names)
        clips, cmask = D.gather_ctx(rng, np.arange(N), np.full(N, 2, np.int32), mode="full", drop_prob=0.0)
        st = mx.array(D.ST_nom)
        kp = mx.array(D.KP)
        sc = model.trunk.encode_shape(kp, st)
        z = model.encode_ctx(mx.array(clips), mx.array(cmask), sc, st)
        if isinstance(z, tuple):
            z = z[-1]
        mx.eval(z)
        Z = np.asarray(z)                                           # (N, NO, d)
        ex = (D.ST_true[..., 12] > 0.5) & cmask.any(axis=-1)        # only existing objects with >=1 context clip
        dr = D.DR                                                   # (N, NO, 5): fric, mass, dx, dy, dz
        Y = np.stack([np.log(np.maximum(dr[..., 0], 1e-3)),
                      np.log(np.maximum(dr[..., 1], 1e-3)),
                      dr[..., 2] * 100.0, dr[..., 3] * 100.0, dr[..., 4] * 100.0], axis=-1)
        return Z[ex], Y[ex]

    Xtr, Ytr = collect(D_tr, 101)
    Xte, Yte = collect(D_te, 202)
    if len(Xtr) < 10 or len(Xte) < 10:
        return {}
    Xtr, Ytr = Xtr.astype(np.float64), Ytr.astype(np.float64)
    Xte, Yte = Xte.astype(np.float64), Yte.astype(np.float64)
    mu, sd = Xtr.mean(0, keepdims=True), np.maximum(Xtr.std(0, keepdims=True), 1e-5)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr_b = np.c_[Xtr, np.ones(len(Xtr))]
    Xte_b = np.c_[Xte, np.ones(len(Xte))]
    reg = np.eye(Xtr_b.shape[1]) * 10.0
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xtr_b.T @ Xtr_b + reg, Xtr_b.T @ Ytr)
    pred = Xte_b @ W
    names = ["log_fric", "log_mass", "com_dx_cm", "com_dy_cm", "com_dz_cm"]
    res = {"n_train_objs": int(len(Xtr)), "n_test_objs": int(len(Xte))}
    for k, nm in enumerate(names):
        ss_res = np.sum((Yte[:, k] - pred[:, k]) ** 2)
        ss_tot = np.sum((Yte[:, k] - Yte[:, k].mean()) ** 2) + 1e-8
        res[nm] = round(float(1.0 - ss_res / ss_tot), 4)
    res["com_3d_mean_r2"] = round(float(np.mean([res["com_dx_cm"], res["com_dy_cm"], res["com_dz_cm"]])), 4)
    return res


def eval_icl(arm, model_path, out_json, sc_dir=ICL_SC):
    use_true = (arm == "oracle_true")
    use_ctx = arm in ("icl_extkpt", "icl_qcond", "icl_flow_corr")
    use_flow = (arm == "icl_flow_corr")
    D_te = ICLData(sc_dir, split="test", use_true_phys=use_true)
    model = build_arm(arm)
    model.load_weights(str(model_path))
    model.eval()

    # Strictly episode-disjoint leave-one-episode-out eval across ALL held-out test bundles (ep in {0, 1, 2}):
    # for each bundle from episode e, context clips come strictly from episodes != e (+ probe for full/wrong_draw).
    X = D_te.BX
    U_cmd = D_te.BU
    sc_ids = D_te.BSC
    ep_ids = D_te.BEP
    st_all = D_te.ST[sc_ids]
    kp_all = D_te.KP[sc_ids]

    # Map each test instance (layout L, draw d) to a DIFFERENT draw d' = (d + 1) % 3 of the SAME unseen layout L!
    name_to_idx = {n: idx for idx, n in enumerate(D_te.names)}
    wrong_map = np.array([
        name_to_idx[f"{D_te.bases[j]}_d{(D_te.draws[j] + 1) % 3}"] for j in range(len(D_te.names))
    ], dtype=np.int32)

    modes = ["matched", "matched_taskonly", "wrong_draw", "empty"] if use_ctx else ["empty"]
    out = {"arm": arm, "model": str(model_path), "test_instances": len(D_te.names), "eval_bundles_loo": int(len(X)), "modes": {}}

    # Ground-truth failure & motion masks
    o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13)
    o1t = X[:, -1, :NO * 13].reshape(-1, NO, 13)
    ex = st_all[:, :, 12] > 0.5
    t0 = WM._tilt_np(o0)
    tt = WM._tilt_np(o1t)
    nf = lambda o1, t1: (((t1 >= TOPPLE_DEG) & (t0 < TOPPLE_DEG))
                         | ((o1[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02))) & ex
    tf = nf(o1t, tt)
    f_win = tf.any(axis=1)
    moved_gt = ((np.linalg.norm(o1t[..., :3] - o0[..., :3], axis=-1) > 0.002) | (np.abs(tt - t0) > 2.0)) & ex

    per_inst_mse, per_inst_med = {}, {}
    N_inst = len(D_te.names)
    for mode in modes:
        rng = np.random.default_rng(20261204)
        # Pre-sample deterministic episode-disjoint context for every (inst, ep in 0..2)
        c_tbl = np.zeros((N_inst, 3, NO, K_CTX, CLIP_DIM), dtype=np.float32)
        m_tbl = np.zeros((N_inst, 3, NO, K_CTX), dtype=bool)
        for he in range(3):
            if mode == "matched":
                c_tbl[:, he], m_tbl[:, he] = D_te.gather_ctx(rng, np.arange(N_inst), np.full(N_inst, he, np.int32), mode="full")
            elif mode == "matched_taskonly":
                c_tbl[:, he], m_tbl[:, he] = D_te.gather_ctx(rng, np.arange(N_inst), np.full(N_inst, he, np.int32), mode="task")
            elif mode == "wrong_draw":
                c_tbl[:, he], m_tbl[:, he] = D_te.gather_ctx(rng, wrong_map, np.full(N_inst, he, np.int32), mode="full")
            else:
                c_tbl[:, he], m_tbl[:, he] = D_te.gather_ctx(rng, np.arange(N_inst), np.full(N_inst, he, np.int32), mode="empty")

        preds = []
        errs_per_obj = []
        for i0 in range(0, len(X), 256):
            sl = slice(i0, min(len(X), i0 + 256))
            x = mx.array(X[sl, 0])
            st = mx.array(st_all[sl])
            kp = mx.array(kp_all[sl])
            u_b = mx.array(U_cmd[sl])
            cb = mx.array(c_tbl[sc_ids[sl], ep_ids[sl]])
            mb = mx.array(m_tbl[sc_ids[sl], ep_ids[sl]])
            sc = model.trunk.encode_shape(kp, st)
            ctx = model.encode_ctx(cb, mb, sc, st)
            for t in range(X.shape[1] - 1):
                x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc, ctx, sample_flow=False)
            e_obj = WM.state_err_per_obj(x, mx.array(X[sl, -1]))
            mx.eval(x, e_obj)
            preds.append(np.asarray(x))
            errs_per_obj.append(np.asarray(e_obj))

        xn = np.concatenate(preds, axis=0)
        eobj = np.concatenate(errs_per_obj, axis=0)
        o1p = xn[:, :NO * 13].reshape(-1, NO, 13)
        tp = WM._tilt_np(o1p)
        pf = nf(o1p, tp)
        pw = pf.any(axis=1)
        drop_p = (o1p[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02) & ex
        eff_det = np.where((t0 < TOPPLE_DEG) & ex, np.where(drop_p, 90.0, tp), 0.0)
        auroc_det = WM._auroc_np(f_win, eff_det.max(axis=1))

        nc_mse = float(eobj[moved_gt].mean()) if moved_gt.any() else 0.0
        nc_med = float(np.median(eobj[moved_gt])) if moved_gt.any() else 0.0
        win_rec = float(pw[f_win].mean()) if f_win.any() else 0.0
        win_fa = float((~f_win[pw]).mean()) if pw.any() else 0.0
        obj_rec = float((tf & pf).sum() / max(tf.sum(), 1))
        obj_fa1k = float(1000.0 * (~tf & pf).sum() / max(ex.sum(), 1))

        # Per-instance near-contact MSE & median for paired layout win-rate (matched vs wrong_draw)
        imse, imed = {}, {}
        for j in range(N_inst):
            mj = (sc_ids == j)[:, None] & moved_gt
            if mj.any():
                imse[j] = float(eobj[mj].mean())
                imed[j] = float(np.median(eobj[mj]))
        per_inst_mse[mode] = imse
        per_inst_med[mode] = imed

        m_entry = {
            "near_contact_mse": round(nc_mse, 3),
            "near_contact_med": round(nc_med, 3),
            "auroc_det": round(auroc_det, 4) if auroc_det is not None else None,
            "win_recall": round(win_rec, 4),
            "win_fa": round(win_fa, 4),
            "obj_recall": round(obj_rec, 4),
            "obj_fa_per_1k": round(obj_fa1k, 2),
            "failures": int(tf.sum()),
            "caught": int((tf & pf).sum()),
        }

        if use_flow:
            # K=8 trajectory-coherent flow rollouts (corr=True, temp=0.5)
            mx.random.seed(42)
            k_copies = 8
            preds_k = []
            for i0 in range(0, len(X), 64):
                sl = slice(i0, min(len(X), i0 + 64))
                bs = sl.stop - sl.start
                x = mx.repeat(mx.array(X[sl, 0]), k_copies, axis=0)
                st = mx.repeat(mx.array(st_all[sl]), k_copies, axis=0)
                kp = mx.repeat(mx.array(kp_all[sl]), k_copies, axis=0)
                u_b = mx.repeat(mx.array(U_cmd[sl]), k_copies, axis=0)
                cb = mx.repeat(mx.array(c_tbl[sc_ids[sl], ep_ids[sl]]), k_copies, axis=0)
                mb = mx.repeat(mx.array(m_tbl[sc_ids[sl], ep_ids[sl]]), k_copies, axis=0)
                sc = model.trunk.encode_shape(kp, st)
                ctx = model.encode_ctx(cb, mb, sc, st)
                z_fixed = mx.random.normal((bs * k_copies, NO, 12)) * 0.5
                for t in range(X.shape[1] - 1):
                    x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc, ctx,
                                   sample_flow=True, n_flow_steps=4, r_init=z_fixed, temp=0.5)
                mx.eval(x)
                preds_k.append(np.asarray(x).reshape(bs, k_copies, -1))
            xn_k = np.concatenate(preds_k, axis=0)
            o1_k = xn_k[..., :NO * 13].reshape(-1, k_copies, NO, 13)
            t_k = WM._tilt_np(o1_k)
            pf_k = (((t_k >= TOPPLE_DEG) & (t0[:, None, :] < TOPPLE_DEG))
                    | ((o1_k[..., 2] < TABLE_Z - 0.02) & (o0[:, None, :, 2] >= TABLE_Z - 0.02))) & ex[:, None, :]
            n_win = pf_k.any(2).sum(1)
            n_obj = pf_k.sum(1)
            auroc_fl = WM._auroc_np(f_win, n_win / float(k_copies))
            fl_res = {"auroc_flow": round(auroc_fl, 4) if auroc_fl is not None else None}
            for v in (2, 4, 6):
                pw_v = n_win >= v
                pf_v = n_obj >= v
                fl_res[f"vote_{v}"] = {
                    "win_recall": round(float(pw_v[f_win].mean()), 4),
                    "win_fa": round(float((~f_win[pw_v]).mean()), 4) if pw_v.any() else None,
                    "obj_recall": round(float((tf & pf_v).sum() / max(tf.sum(), 1)), 4),
                    "obj_fa_per_1k": round(float(1000.0 * (~tf & pf_v).sum() / max(ex.sum(), 1)), 2),
                }
            m_entry["flow_k8_t05"] = fl_res

        out["modes"][mode] = m_entry

    if "matched" in per_inst_mse and "wrong_draw" in per_inst_mse:
        common = sorted(set(per_inst_mse["matched"]) & set(per_inst_mse["wrong_draw"]))
        wins_mse = sum(1 for j in common if per_inst_mse["matched"][j] < per_inst_mse["wrong_draw"][j])
        wins_med = sum(1 for j in common if per_inst_med["matched"][j] < per_inst_med["wrong_draw"][j])
        out["matched_beats_wrong_draw_mse"] = f"{wins_mse}/{len(common)} ({100.0 * wins_mse / max(len(common), 1):.1f}%)"
        out["matched_beats_wrong_draw_med"] = f"{wins_med}/{len(common)} ({100.0 * wins_med / max(len(common), 1):.1f}%)"

    if use_ctx:
        D_tr = ICLData(sc_dir, split="train", use_true_phys=False)
        out["ridge_probe_r2"] = _ridge_probe(model, D_tr, D_te)

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(f"EVAL_ICL {arm}:", json.dumps(out), flush=True)
    return out


def smoke():
    """Fast math, forward/backward, and speed check on g000_d0.npz."""
    # Verify exact body-frame rotvec identity & 90 deg rotation
    q0 = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    q90 = np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]], np.float32)
    rv = _quat_rel_rotvec_np(q0, q90)
    assert np.allclose(rv, [[np.pi / 2, 0.0, 0.0]], atol=1e-5), rv

    f0 = ICL_SC / "g000_d0.npz"
    assert f0.exists(), f"Missing {f0}"
    d = np.load(f0)
    ex = d["static"][:, 12] > 0.5
    clips_p = extract_ep_clips(d["ps"].astype(np.float32), ex)
    n_tot = sum(len(c) for c in clips_p)
    assert n_tot > 0, "Expected probe contact clips on g000_d0"
    print(f"CLIP_OK g000_d0 probe clips per obj={[len(c) for c in clips_p]} total={n_tot}", flush=True)

    # Speed + backward smoke on B=128
    B = 128
    x = mx.array(np.repeat(d["X"][:1, 0], B, axis=0).astype(np.float32))
    cm = mx.array(np.repeat(d["U"][:1, :2 * U], B, axis=0).astype(np.float32))
    tg = mx.array(np.repeat(d["X"][:1, 1:1 + U], B, axis=0).astype(np.float32))
    st = mx.array(np.repeat(d["static_nom"][None], B, axis=0).astype(np.float32))
    kp = mx.array(np.repeat(np.load(KDIR / "g000.npz")["kpts"][None], B, axis=0).astype(np.float32))
    wobj = st[..., 12] / mx.maximum(mx.sum(st[..., 12], axis=1, keepdims=True), 1.0)
    clips = mx.random.normal((B, NO, K_CTX, CLIP_DIM))
    cmask = mx.ones((B, NO, K_CTX), dtype=mx.bool_)

    for arm in ("nom_noctx", "icl_extkpt"):
        m = build_arm(arm)
        opt = optim.AdamW(3e-4, weight_decay=1e-4)
        mx.eval(m.parameters())

        def lfn(model, x, cm, tg, st, kp, wobj, clips, cmask):
            sc = model.trunk.encode_shape(kp, st)
            ctx = model.encode_ctx(clips, cmask, sc, st)
            lo = mx.array(0.0); lh = mx.array(0.0)
            for u in range(U):
                x = model.step(x, st, cm[:, 2 * u:2 * u + 2], kp, sc, ctx)
                wu = 1.0 if u == 0 else 0.5
                lo = lo + mx.mean(mx.sum(WM.state_err_per_obj(x, tg[:, u]) * wobj, axis=1)) * wu
                lh = lh + mx.mean(WM.hand_err(x, tg[:, u])) * wu
            return lo + lh

        lg = nn.value_and_grad(m, lfn)
        state = [m.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def stp(x, cm, tg, st, kp, wobj, clips, cmask):
            loss, grads = lg(m, x, cm, tg, st, kp, wobj, clips, cmask)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(m, grads)
            return loss

        for i in range(15):
            if i == 5:
                mx.eval(state); t0 = time.time()
            l = stp(x, cm, tg, st, kp, wobj, clips, cmask)
            mx.eval(l, state)
        dt = (time.time() - t0) / 10
        assert np.isfinite(float(l)), f"NaN loss in {arm}"
        print(f"SMOKE_OK {arm:11s}: loss={float(l):.2f} | {dt * 1000:5.1f} ms/step (15k steps = {15000 * dt / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        smoke()
    elif a[0] == "train":
        train(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else 0)
    elif a[0] == "eval":
        eval_icl(a[1], a[2], a[3])
    else:
        raise SystemExit(f"unknown cmd: {a[0]}")
