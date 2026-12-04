"""Fast MLX World Model for Apple Silicon iteration (pnp_protocol state_filter_v2.wm_gso.mlx_extkpt_kc1).

Three pre-registered arms trained from scratch on the 200-scene dev set (results/program_b/wm_gso/mlx_dev/scenes/):
  base        : exact wm_v3 box-descriptor transformer (12 box descriptors, dx + axis-angle head, unweighted state_err)
  extkpt      : 24 clean exterior FPS keypoints (8 base-rim + 16 exterior FPS, 0% internal faces; box extents dropped,
                mass/COM/friction kept) + vectorized all-pairs object-object & swept-gripper (t, t+0.1s, t+0.2s) contact
                features + pairwise contact attention bias + body-frame keypoint-displacement -> Newton-Schulz polar
                Procrustes SO(3) pose head + contact/motion-weighted object loss
  extkpt_shuf : identical to extkpt, with each object's 24 keypoints swapped for a fixed random other object's keypoints

Includes offline evaluation on all 9 held-out site layouts (results/program_b/wm_gso/site/*_held.npz, exact same
45 deg topple / 2 cm drop failure taxonomy as wm_points.fit) and numpy/PyTorch weight export.

usage:
  .venv/bin/python eval/wm_mlx.py smoke
  .venv/bin/python eval/wm_mlx.py train <arm> <out.safetensors> <steps> [every]
  .venv/bin/python eval/wm_mlx.py fit <arm> <model.safetensors> <out.json>
"""
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SC_DEFAULT = ROOT / "results/program_b/wm_gso/mlx_dev/scenes"
KDIR = ROOT / "results/program_b/wm_gso/ext_kpts"
SITE_DIR = ROOT / "results/program_b/wm_gso/site"
SHAPE_DIR = ROOT / "results/program_b/wm_gso/shapecheck"

SITES = ("t3", "h28", "k03", "h17", "h05", "h35", "k09", "k05", "k16")
NO, NK, NBASE, NF = 8, 24, 8, 9
D1 = NO * 13 + 4
D2 = D1 + 11
U = 4
TABLE_Z = 0.25          # exact P.TABLE_Z in eval/pnp_task.py
TOPPLE_DEG = 45.0       # exact P.TOPPLE_DEG in eval/pnp_task.py
B_PLAY, B_BUND = 80, 48  # B = 128 total (fast on M5, ~37.5% near-miss bundles)
W_MOVE = 5.0            # contact/motion-weighted object loss multiplier (moved/tilted objects)


# ------------------------------------------------------------------------------------------------ geometry / SO(3) math in MLX
def quat_to_mat(q):
    """q (..., 4) [w, x, y, z] -> R (..., 3, 3)"""
    q = q / mx.maximum(mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)), 1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    row0 = mx.stack([r00, r01, r02], axis=-1)
    row1 = mx.stack([r10, r11, r12], axis=-1)
    row2 = mx.stack([r20, r21, r22], axis=-1)
    return mx.stack([row0, row1, row2], axis=-2)


def rot6_from_quat(q):
    """Exact match to wm_v2.rot6: first two columns of R(q), shape (..., 6)."""
    R = quat_to_mat(q)
    return mx.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def mat_to_quat(R):
    """Branchless stable conversion from SO(3) matrix R (..., 3, 3) -> unit quat (..., 4) with w >= 0."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    # 4 candidate quaternions (one always has large norm >= 0.5)
    t0 = mx.maximum(1.0 + m00 + m11 + m22, 1e-8)
    q0 = mx.stack([t0, m21 - m12, m02 - m20, m10 - m01], axis=-1)
    t1 = mx.maximum(1.0 + m00 - m11 - m22, 1e-8)
    q1 = mx.stack([m21 - m12, t1, m01 + m10, m02 + m20], axis=-1)
    t2 = mx.maximum(1.0 - m00 + m11 - m22, 1e-8)
    q2 = mx.stack([m02 - m20, m01 + m10, t2, m12 + m21], axis=-1)
    t3 = mx.maximum(1.0 - m00 - m11 + m22, 1e-8)
    q3 = mx.stack([m10 - m01, m02 + m20, m12 + m21, t3], axis=-1)

    c0 = (m00 + m11 + m22) > 0.0
    c1 = (m00 >= m11) & (m00 >= m22)
    c2 = m11 >= m22
    q = mx.where(c0[..., None], q0, mx.where(c1[..., None], q1, mx.where(c2[..., None], q2, q3)))
    q = q / mx.maximum(mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)), 1e-8)
    return mx.where(q[..., :1] < 0.0, -q, q)


def aa_to_quat(aa):
    """Axis-angle (..., 3) -> unit quaternion (..., 4), exact match to pnp_sjf.aa_to_quat."""
    ang = mx.sqrt(mx.sum(aa * aa, axis=-1, keepdims=True) + 1e-12)
    half = 0.5 * ang
    s = mx.sin(half) / ang
    return mx.concatenate([mx.cos(half), aa * s], axis=-1)


def quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return mx.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def _mm3(A, B):
    """Exact FP32 3x3 batched matrix multiply (avoids M5 TensorOps FP16 rounding on tiny 3x3 @)."""
    return mx.sum(A[..., :, :, None] * B[..., None, :, :], axis=-2)


def polar_procrustes(dp):
    """Instant-Policy-style keypoint-displacement -> rigid SE(3) update via differentiable Newton-Schulz polar decomposition.
    dp: (B, NO, 6, 3) predicted displacements of 6 canonical unit anchors [+-ex, +-ey, +-ez].
    Returns: dx (B, NO, 3) translation delta (m), dR (B, NO, 3, 3) optimal SO(3) rotation delta.
    At dp = 0: dx = 0, dR = I_3 exactly."""
    mean_dp = mx.mean(dp, axis=-2)                          # (B, NO, 3)
    dx = mean_dp * 0.02                                     # translation scale 2 cm
    rel = (dp - mean_dp[..., None, :]) * 0.15               # relative keypoint deformation
    # Canonical anchors P0 = [+ex, -ex, +ey, -ey, +ez, -ez]:
    # H = I_3 + 0.5 * sum_k rel_k p_k^T = I_3 + 0.5 * [(rel_0 - rel_1), (rel_2 - rel_3), (rel_4 - rel_5)]
    c0 = 0.5 * (rel[..., 0, :] - rel[..., 1, :])
    c1 = 0.5 * (rel[..., 2, :] - rel[..., 3, :])
    c2 = 0.5 * (rel[..., 4, :] - rel[..., 5, :])
    I3 = mx.eye(3, dtype=dp.dtype)
    H = I3 + mx.stack([c0, c1, c2], axis=-1)                # (B, NO, 3, 3)
    # Normalize by Frobenius norm so all singular values <= 1 < sqrt(3) -> guaranteed quadratic convergence
    fnorm = mx.maximum(mx.sqrt(mx.sum(H * H, axis=(-2, -1), keepdims=True)), 1e-5)
    Y = H / fnorm
    for _ in range(6):
        Y = 0.5 * _mm3(Y, 3.0 * I3 - _mm3(Y.swapaxes(-1, -2), Y))
    # Ensure det(Y) = +1 (protect against rare reflection early in training)
    det = (Y[..., 0, 0] * (Y[..., 1, 1] * Y[..., 2, 2] - Y[..., 1, 2] * Y[..., 2, 1])
           - Y[..., 0, 1] * (Y[..., 1, 0] * Y[..., 2, 2] - Y[..., 1, 2] * Y[..., 2, 0])
           + Y[..., 0, 2] * (Y[..., 1, 0] * Y[..., 2, 1] - Y[..., 1, 1] * Y[..., 2, 0]))
    sign = mx.where(det < 0.0, -1.0, 1.0)[..., None, None]
    dR = mx.concatenate([Y[..., :, :2], Y[..., :, 2:3] * sign], axis=-1)
    return dx, dR


def cross3(a, b):
    return mx.stack([
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ], axis=-1)


def finger_points_local(fg):
    """Exact 9 Panda finger + palm keypoints in hand-site frame (B, 9, 3), matching wm_d3._fingers."""
    o = fg * 0.5                                            # (B, 1)
    z = mx.zeros_like(o)
    pts = []
    for s in (1.0, -1.0):
        pts.append(mx.concatenate([z, s * (o + 0.0055), z + 0.010], axis=-1))
        pts.append(mx.concatenate([z, s * (o + 0.0260), z - 0.020], axis=-1))
        pts.append(mx.concatenate([z + 0.0144, s * (o + 0.0157), z], axis=-1))
        pts.append(mx.concatenate([z - 0.0144, s * (o + 0.0157), z], axis=-1))
    pts.append(mx.concatenate([z, z, z - 0.060], axis=-1))
    return mx.stack(pts, axis=1)                            # (B, 9, 3)


def swept_contact_features(x, st, kpts, cmd2):
    """Fast vectorized (100% GPU matmul, ~2 ms/step) exterior-keypoint contact geometry:
      1. Support features (11 dims/obj): 8-dir COM margin inside posed base-rim (slots 0..7 + any pt within 5 mm of zmin),
         COM height above zmin, zmin above table, min-margin / COM-height stability ratio.
      2. All-pairs object-object contact (edge_ij (B, NO, NO, 10) + pooled per-object 16 dims): closest-point distance,
         offset, relative contact velocity, touched leverage heights for ALL pairs via single bmm (no nearest-1 loss!).
      3. Swept gripper-object contact (18 dims/obj): closest-point distance, offset, touched leverage height, and proximity
         to the 9 Panda finger/palm keypoints at 3 swept hand poses along cmd2 (t, t+0.1s, t+0.2s) -> fixes mid-step blindness!
    All inputs computed with stop_gradient (exact geometric observations of the current state + planned step)."""
    x = mx.stop_gradient(x)
    B = x.shape[0]
    o = x[:, :NO * 13].reshape(B, NO, 13)
    ex = st[..., 12] > 0.5                                  # (B, NO)
    ex_f = ex.astype(mx.float32)

    pos, q, lv, av = o[..., :3], o[..., 3:7], o[..., 7:10], o[..., 10:13]
    R = quat_to_mat(q)                                      # (B, NO, 3, 3)
    # Posed exterior keypoints in world frame: (B, NO, NK, 3)
    rw = mx.einsum("bnij,bnpj->bnpi", R, kpts)
    pw = pos[:, :, None, :] + rw
    vp = lv[:, :, None, :] + cross3(mx.broadcast_to(av[:, :, None, :], rw.shape), rw)

    z = pw[..., 2]                                          # (B, NO, NK)
    zmin = mx.min(z, axis=-1)                               # (B, NO)
    zmax = mx.max(z, axis=-1)                               # (B, NO)
    hgt = mx.maximum(zmax - zmin, 0.005)                    # (B, NO)
    com = pos + mx.einsum("bnij,bnj->bni", R, st[..., 6:9])

    # 1. Clean support margins (8 world-xy directions) using points within 5 mm of zmin (always includes base rim when upright)
    ang = mx.arange(8, dtype=mx.float32) * (2.0 * np.pi / 8.0)
    dirs = mx.stack([mx.cos(ang), mx.sin(ang)], axis=-1)    # (8, 2)
    rel_xy = pw[..., :2] - com[:, :, None, :2]              # (B, NO, NK, 2)
    proj = mx.einsum("bnpk,dk->bnpd", rel_xy, dirs)         # (B, NO, NK, 8)
    sup = (z <= (zmin[:, :, None] + 0.005))[..., None]      # (B, NO, NK, 1)
    marg = mx.max(mx.where(sup, proj, -1.0), axis=2)        # (B, NO, 8)
    h_com = mx.maximum(com[..., 2] - zmin, 0.003)
    min_marg = mx.min(marg, axis=-1)
    f_sup = mx.concatenate([
        marg / 0.01,
        (h_com / 0.05)[..., None],
        ((zmin - TABLE_Z) / 0.01)[..., None],
        mx.clip(min_marg / h_com, -2.0, 2.0)[..., None],
    ], axis=-1)                                             # (B, NO, 11)

    # 2. Exact FP32 ALL-PAIRS object-object closest points (avoids |a|^2+|b|^2-2ab cancellation & M5 FP16 matmul rounding!)
    flat = pw.reshape(B, NO * NK, 3)
    diff_oo = flat[:, :, None, :] - flat[:, None, :, :]
    d2 = mx.sum(diff_oo * diff_oo, axis=-1)
    d2 = d2.reshape(B, NO, NK, NO, NK).transpose(0, 1, 3, 2, 4).reshape(B, NO, NO, NK * NK)
    flat_idx = mx.argmin(d2, axis=-1)                       # (B, NO, NO)
    d2_min = mx.min(d2, axis=-1)                            # (B, NO, NO)
    dij = mx.sqrt(d2_min + 1e-10)                           # (B, NO, NO)

    eye_bad = mx.eye(NO, dtype=mx.bool_)[None, :, :]
    pair_ok = ex[:, :, None] & ex[:, None, :] & (~eye_bad)  # (B, NO, NO)
    dij_m = mx.where(pair_ok, dij, 1.0)

    pi = flat_idx // NK                                     # (B, NO, NO) point index on object i
    pj = flat_idx % NK                                      # (B, NO, NO) point index on object j
    # Gather closest points ci (on i) and cj (on j) and their velocities
    ci = mx.take_along_axis(pw[:, :, None, :, :], pi[:, :, :, None, None], axis=3)[..., 0, :]       # (B, NO, NO, 3)
    cj = mx.take_along_axis(pw[:, None, :, :, :], pj[:, :, :, None, None], axis=3)[..., 0, :]       # (B, NO, NO, 3)
    vi = mx.take_along_axis(vp[:, :, None, :, :], pi[:, :, :, None, None], axis=3)[..., 0, :]
    vj = mx.take_along_axis(vp[:, None, :, :, :], pj[:, :, :, None, None], axis=3)[..., 0, :]

    w_pair = mx.exp(-dij_m / 0.015) * pair_ok.astype(mx.float32)                                    # (B, NO, NO)
    hi_touch = (ci[..., 2] - zmin[:, :, None]) / hgt[:, :, None]
    hj_touch = (cj[..., 2] - zmin[:, None, :]) / hgt[:, None, :]
    edge_ij = mx.concatenate([
        mx.clip(dij_m / 0.02, 0.0, 5.0)[..., None],
        w_pair[..., None],
        mx.clip((cj - ci) / 0.02, -5.0, 5.0),
        mx.clip((vj - vi) / 0.1, -5.0, 5.0),
        mx.clip(hi_touch, 0.0, 1.5)[..., None],
        mx.clip(hj_touch, 0.0, 1.5)[..., None],
    ], axis=-1) * pair_ok.astype(mx.float32)[..., None]     # (B, NO, NO, 10)

    # Pool across ALL neighbours: (a) closest neighbour features (10) + (b) soft-weighted sum of close contacts (6)
    j_min = mx.argmin(dij_m, axis=-1)                       # (B, NO)
    e_closest = mx.take_along_axis(edge_ij, j_min[:, :, None, None], axis=2)[:, :, 0, :]            # (B, NO, 10)
    w_sum = mx.sum(w_pair, axis=-1, keepdims=True)          # (B, NO, 1)
    w_norm = w_pair / mx.maximum(w_sum, 1e-4)
    # Proximity-weighted offset (3), rel_vel (3), touched height (1) -> multi-neighbour aggregate!
    e_multi = mx.concatenate([
        mx.clip(w_sum, 0.0, 5.0),
        mx.sum(w_norm[..., None] * edge_ij[..., 2:5], axis=2),
        mx.sum(w_norm[..., None] * edge_ij[..., 5:8], axis=2),
        mx.sum(w_norm[..., None] * edge_ij[..., 8:9], axis=2),
    ], axis=-1)                                             # (B, NO, 8)

    # 3. Swept gripper-object contact at 3 poses along cmd2: t (hp), t+0.1s (cmd2[:,0]), t+0.2s (cmd2[:,1])
    hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
    Rh = quat_to_mat(hq)                                    # (B, 3, 3)
    # Approximate finger opening at cmd0/cmd1: grip > 0.9 -> closing toward 0, < -0.9 -> opening toward 0.08
    fg0 = mx.where(cmd2[:, 0:1, 3] > 0.9, mx.maximum(fg - 0.015, 0.0),
                   mx.where(cmd2[:, 0:1, 3] < -0.9, mx.minimum(fg + 0.015, 0.08), fg))
    fg1 = mx.where(cmd2[:, 1:2, 3] > 0.9, mx.maximum(fg0 - 0.015, 0.0),
                   mx.where(cmd2[:, 1:2, 3] < -0.9, mx.minimum(fg0 + 0.015, 0.08), fg0))
    sweep_poses = [(hp, fg), (cmd2[:, 0, :3], fg0), (cmd2[:, 1, :3], fg1)]
    f_hand_list = []
    for h_p, h_fg in sweep_poses:
        fl = finger_points_local(h_fg)                      # (B, 9, 3)
        fw = h_p[:, None, :] + mx.einsum("bij,bfj->bfi", Rh, fl)  # (B, 9, 3)
        # Exact FP32 squared distance between flat (B, NO*NK, 3) and fw (B, 9, 3)
        diff_oh = flat[:, :, None, :] - fw[:, None, :, :]
        dh2 = mx.sum(diff_oh * diff_oh, axis=-1).reshape(B, NO, NK * NF)
        ih = mx.argmin(dh2, axis=-1)                        # (B, NO)
        dh = mx.sqrt(mx.min(dh2, axis=-1) + 1e-10)          # (B, NO)
        p_idx = ih // NF
        f_idx = ih % NF
        cpi = mx.take_along_axis(pw, p_idx[:, :, None, None], axis=2)[:, :, 0, :]                   # (B, NO, 3)
        cpf = mx.take_along_axis(fw[:, None, :, :], f_idx[:, :, None, None], axis=2)[:, :, 0, :]    # (B, NO, 3)
        wh = mx.exp(-dh / 0.015)
        f_hand_list.append(mx.concatenate([
            mx.clip(dh / 0.02, 0.0, 5.0)[..., None],
            wh[..., None],
            mx.clip((cpf - cpi) / 0.02, -5.0, 5.0),
            mx.clip(((cpi[..., 2] - zmin) / hgt), 0.0, 1.5)[..., None],
        ], axis=-1))                                        # (B, NO, 6)
    f_hand = mx.concatenate(f_hand_list, axis=-1)           # (B, NO, 18)

    obj_c = mx.clip(mx.concatenate([f_sup, e_closest, e_multi, f_hand], axis=-1), -10.0, 10.0) * ex_f[..., None]
    return obj_c, edge_ij                                   # (B, NO, 47), (B, NO, NO, 10)


# ------------------------------------------------------------------------------------------------ Models
class SDPAEdgeBlock(nn.Module):
    """Pre-LN Transformer block with optional additive pairwise attention bias (for object-object contact edges)."""

    def __init__(self, d=128, heads=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, 2 * d)
        self.f2 = nn.Linear(2 * d, d)
        self.heads = heads
        self.scale = (d // heads) ** -0.5

    def __call__(self, x, mask_bias=None):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, T, 3, self.heads, D // self.heads)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask_bias)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(y)
        return x + self.f2(nn.gelu(self.f1(self.n2(x))))


class BaseWM(nn.Module):
    """Exact wm_v3 box-descriptor transformer in compiled MLX (same inputs, outputs, and capacity)."""

    def __init__(self, d=128, layers=4):
        super().__init__()
        TOK, ROB = 40, 31
        self.eo1 = nn.Linear(TOK, d); self.eo2 = nn.Linear(d, d)
        self.er1 = nn.Linear(ROB, d); self.er2 = nn.Linear(d, d)
        self.blocks = [SDPAEdgeBlock(d, 4) for _ in range(layers)]
        self.ho1 = nn.Linear(d, d); self.ho2 = nn.Linear(d, 12)
        self.hh1 = nn.Linear(d, d); self.hh2 = nn.Linear(d, 10)
        self.C = mx.array([0.56, 0.0, 0.4], dtype=mx.float32)

    def __call__(self, x, st, cmd2, kpts=None):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        tg, grip = x[:, NO * 13:NO * 13 + 3], x[:, NO * 13 + 3:NO * 13 + 4]
        hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]
        C = self.C
        stn = mx.concatenate([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], axis=-1)
        rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).reshape(B, NO, 6)
        tok = mx.concatenate([
            (o[..., :3] - hp[:, None]) / 0.05,
            (o[..., :3] - tg[:, None]) / 0.05,
            (o[..., :3] - C) / 0.2,
            rot6_from_quat(o[..., 3:7]),
            o[..., 7:10] / 0.1,
            o[..., 10:13] / 2.0,
            stn,
            rel,
        ], axis=-1)
        rob = mx.concatenate([
            (tg - C) / 0.2, (hp - C) / 0.2, rot6_from_quat(hq), hv / 0.1, fg / 0.04, grip,
            ((cmd2[..., :3] - tg[:, None]) / 0.04).reshape(B, 6),
            ((cmd2[..., :3] - hp[:, None]) / 0.04).reshape(B, 6),
            cmd2[..., 3],
        ], axis=-1)
        ho = self.eo2(nn.relu(self.eo1(tok)))
        hr = self.er2(nn.relu(self.er1(rob)))
        h = mx.concatenate([hr[:, None, :], ho], axis=1)
        # Padding mask: (B, 1, 1, 9), 0 for valid, -1e9 for absent objects
        pad = mx.concatenate([mx.zeros((B, 1), dtype=mx.bool_), st[..., 12] < 0.5], axis=1)
        mb = mx.where(pad[:, None, None, :], -1e9, 0.0)
        for blk in self.blocks:
            h = blk(h, mb)
        return self.ho2(nn.relu(self.ho1(h[:, 1:]))), self.hh2(nn.relu(self.hh1(h[:, 0])))

    def step(self, x, st, cmd2, kpts=None):
        out, oh = self(x, st, cmd2, kpts)
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        pos = o[..., :3] + out[..., 0:3] * 0.01
        q = quat_mul(aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7])
        q = q / mx.maximum(mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)), 1e-8)
        q = mx.where(q[..., :1] < 0.0, -q, q)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0
        ex = st[..., 12:13]
        o2 = mx.concatenate([pos, q, lv, av], axis=-1) * ex + o * (1.0 - ex)
        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        hp2 = hp + oh[:, 0:3] * 0.01
        hq2 = quat_mul(aa_to_quat(oh[:, 3:6] * 0.1), hq)
        hq2 = hq2 / mx.maximum(mx.sqrt(mx.sum(hq2 * hq2, axis=-1, keepdims=True)), 1e-8)
        hq2 = mx.where(hq2[:, :1] < 0.0, -hq2, hq2)
        hv2 = oh[:, 6:9] * 0.1
        fg2 = mx.clip(fg + oh[:, 9:10] * 0.01, 0.0, 0.085)
        return mx.concatenate([o2.reshape(B, NO * 13), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, hv2, fg2], axis=1)


class ExtKptWM(nn.Module):
    """Exterior-keypoint swept-contact world model with pairwise contact bias and Newton-Schulz polar Procrustes pose head.
    Box half-extents/centre/gyration are DROPPED; object shape enters ONLY through the 24 exterior keypoints."""

    def __init__(self, d=128, layers=4, use_aa=False):
        super().__init__()
        # Object token: rel_hp(3) + rel_tg(3) + pos_C(3) + rot6(6) + lv(3) + av(3) + phys(6: com3, mass, fric, ex) + rel_cmd2(6) = 33
        # Plus swept contact features (47) + pooled exterior shape code (64)
        TOK_STATE, CONTACT_DIM, SHAPE_DIM, ROB = 33, 47, 64, 31
        self.use_aa = use_aa
        self.pt1 = nn.Linear(4, 64); self.pt2 = nn.Linear(64, SHAPE_DIM // 2)  # (x,y,z rel COM + is_base_rim flag)
        self.eo1 = nn.Linear(TOK_STATE + CONTACT_DIM + SHAPE_DIM, d); self.eo2 = nn.Linear(d, d)
        self.er1 = nn.Linear(ROB, d); self.er2 = nn.Linear(d, d)
        self.eb1 = nn.Linear(10, 32); self.eb2 = nn.Linear(32, 4)              # pairwise contact edge -> 4-head attn bias
        self.blocks = [SDPAEdgeBlock(d, 4) for _ in range(layers)]
        # Object head: 12 dims (dx, aa, lv, av) if use_aa else 24 dims (6*3 Procrustes anchors + 6 vel)
        self.ho1 = nn.Linear(d, d); self.ho2 = nn.Linear(d, 12 if use_aa else 24)
        self.hh1 = nn.Linear(d, d); self.hh2 = nn.Linear(d, 10)
        self.C = mx.array([0.56, 0.0, 0.4], dtype=mx.float32)
        self.base_flag = mx.concatenate([mx.ones((NBASE, 1)), mx.zeros((NK - NBASE, 1))], axis=0)

    def encode_shape(self, kpts, st):
        """Encode 24 COM-centred exterior keypoints (with base-rim indicator) via max+mean pool -> (B, NO, 64)."""
        rel_p = (kpts - st[:, :, None, 6:9]) / 0.05
        bf = mx.broadcast_to(self.base_flag[None, None, :, :], (kpts.shape[0], NO, NK, 1))
        h = nn.gelu(self.pt2(nn.gelu(self.pt1(mx.concatenate([rel_p, bf], axis=-1)))))
        return mx.concatenate([mx.max(h, axis=2), mx.mean(h, axis=2)], axis=-1) * st[..., 12:13]

    def step(self, x, st, cmd2, kpts, shape_code=None):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        tg, grip = x[:, NO * 13:NO * 13 + 3], x[:, NO * 13 + 3:NO * 13 + 4]
        hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]
        C = self.C

        if shape_code is None:
            shape_code = self.encode_shape(kpts, st)
        obj_c, edge_ij = swept_contact_features(x, st, kpts, cmd2)

        # Physics scalars ONLY (no box half-extents / box centre / gyration!)
        phys = mx.concatenate([st[..., 6:9] / 0.02, st[..., 9:10] / 0.05, st[..., 11:13]], axis=-1)  # 6 dims
        rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).reshape(B, NO, 6)
        tok = mx.concatenate([
            (o[..., :3] - hp[:, None]) / 0.05,
            (o[..., :3] - tg[:, None]) / 0.05,
            (o[..., :3] - C) / 0.2,
            rot6_from_quat(o[..., 3:7]),
            o[..., 7:10] / 0.1,
            o[..., 10:13] / 2.0,
            phys,
            rel,
            obj_c,
            shape_code,
        ], axis=-1)
        rob = mx.concatenate([
            (tg - C) / 0.2, (hp - C) / 0.2, rot6_from_quat(hq), hv / 0.1, fg / 0.04, grip,
            ((cmd2[..., :3] - tg[:, None]) / 0.04).reshape(B, 6),
            ((cmd2[..., :3] - hp[:, None]) / 0.04).reshape(B, 6),
            cmd2[..., 3],
        ], axis=-1)
        ho = self.eo2(nn.gelu(self.eo1(tok)))
        hr = self.er2(nn.gelu(self.er1(rob)))
        h = mx.concatenate([hr[:, None, :], ho], axis=1)

        # Pairwise attention bias (B, 4, 9, 9): robot row/col = 0, object-object = edge MLP, absent = -1e9
        eb = self.eb2(nn.gelu(self.eb1(edge_ij))).transpose(0, 3, 1, 2)  # (B, 4, NO, NO)
        zeros_row = mx.zeros((B, 4, 1, NO), dtype=eb.dtype)
        zeros_col = mx.zeros((B, 4, NO + 1, 1), dtype=eb.dtype)
        bias = mx.concatenate([zeros_col, mx.concatenate([zeros_row, eb], axis=2)], axis=3)  # (B, 4, 9, 9)
        pad = mx.concatenate([mx.zeros((B, 1), dtype=mx.bool_), st[..., 12] < 0.5], axis=1)
        bias = mx.where(pad[:, None, None, :], -1e9, bias)

        for blk in self.blocks:
            h = blk(h, bias)
        out = self.ho2(nn.gelu(self.ho1(h[:, 1:])))
        oh = self.hh2(nn.gelu(self.hh1(h[:, 0])))

        if self.use_aa:
            pos = o[..., :3] + out[..., 0:3] * 0.01
            q = quat_mul(aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7])
            q = q / mx.maximum(mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)), 1e-8)
            q = mx.where(q[..., :1] < 0.0, -q, q)
            lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0
        else:
            # Keypoint-displacement -> Newton-Schulz polar Procrustes SO(3) pose update
            dp = out[..., :18].reshape(B, NO, 6, 3)
            dx, dR = polar_procrustes(dp)
            pos = o[..., :3] + dx
            R_cur = quat_to_mat(o[..., 3:7])
            R_new = _mm3(dR, R_cur)
            q = mat_to_quat(R_new)
            lv, av = out[..., 18:21] * 0.1, out[..., 21:24] * 2.0
        ex = st[..., 12:13]
        o2 = mx.concatenate([pos, q, lv, av], axis=-1) * ex + o * (1.0 - ex)

        hp2 = hp + oh[:, 0:3] * 0.01
        hq2 = quat_mul(aa_to_quat(oh[:, 3:6] * 0.1), hq)
        hq2 = hq2 / mx.maximum(mx.sqrt(mx.sum(hq2 * hq2, axis=-1, keepdims=True)), 1e-8)
        hq2 = mx.where(hq2[:, :1] < 0.0, -hq2, hq2)
        hv2 = oh[:, 6:9] * 0.1
        fg2 = mx.clip(fg + oh[:, 9:10] * 0.01, 0.0, 0.085)
        return mx.concatenate([o2.reshape(B, NO * 13), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, hv2, fg2], axis=1)


# ------------------------------------------------------------------------------------------------ Losses
def state_err_per_obj(a, b):
    """Exact match to wm_v2.state_err per object -> (B, NO)."""
    B = a.shape[0]
    oa, ob = a[:, :NO * 13].reshape(B, NO, 13), b[:, :NO * 13].reshape(B, NO, 13)
    return (
        mx.sum(((oa[..., :3] - ob[..., :3]) / 0.002) ** 2, axis=-1)
        + mx.sum((rot6_from_quat(oa[..., 3:7]) - rot6_from_quat(ob[..., 3:7])) ** 2, axis=-1) * 10.0
        + mx.sum(((oa[..., 7:10] - ob[..., 7:10]) / 0.02) ** 2, axis=-1) * 0.1
        + mx.sum(((oa[..., 10:13] - ob[..., 10:13]) / 0.5) ** 2, axis=-1) * 0.1
    )


def hand_err(a, b):
    pa, pb = a[:, D1:D1 + 3], b[:, D1:D1 + 3]
    return (
        mx.sum(((pa - pb) / 0.002) ** 2, axis=-1)
        + mx.sum((rot6_from_quat(a[:, D1 + 3:D1 + 7]) - rot6_from_quat(b[:, D1 + 3:D1 + 7])) ** 2, axis=-1) * 10.0
        + mx.sum(((a[:, D1 + 7:D1 + 10] - b[:, D1 + 7:D1 + 10]) / 0.02) ** 2, axis=-1) * 0.1
        + ((a[:, D1 + 10] - b[:, D1 + 10]) / 0.002) ** 2
    )


def _tilt_np(o):
    qx, qy = o[..., 4], o[..., 5]
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx ** 2 + qy ** 2), -1.0, 1.0)))


# ------------------------------------------------------------------------------------------------ Data loading (RAM-lean for 16 GB M5)
def _kpts_pool(names):
    out = []
    for n in names:
        k = np.load(KDIR / f"{n}.npz")["kpts"]
        # keep non-zero slots
        ok = np.abs(k).sum((1, 2)) > 1e-6
        out.append(k[ok])
    return np.concatenate(out, axis=0)


def _load_kpts(names, ST, shuf=False, seed=11):
    K = np.stack([np.load(KDIR / f"{n}.npz")["kpts"] for n in names]).astype(np.float32)
    if shuf:
        pool = _kpts_pool(sorted(p.stem for p in KDIR.glob("[gm]*.npz")))
        idx = np.random.default_rng(seed).integers(len(pool), size=K.shape[:2])
        K = pool[idx].astype(np.float32)
    return K * (ST[..., 12:13] > 0.5)[..., None]


class DevData:
    """Memory-lean flat numpy loader for the 200-scene dev set (keeps RAM < 1 GB)."""

    def __init__(self, sc_dir=SC_DEFAULT, shuf=False):
        fs = sorted(p for p in Path(sc_dir).glob("*.npz") if not p.name.endswith(".tmp.npz"))
        assert fs, f"No scenes found in {sc_dir}"
        self.names = [f.stem for f in fs]
        S, A, ST, BX, BU, BSC = [], [], [], [], [], []
        pw = []
        so = ao = 0
        for j, f in enumerate(fs):
            d = np.load(f)
            st = d["ep_start"]
            ST.append(d["static"].astype(np.float32))
            for e in range(len(st) - 1):
                n = int(st[e + 1] - st[e])
                s0 = so + int(st[e]) + e
                a0 = ao + int(st[e])
                pw += [(s0 + c, a0 + c, j) for c in range(0, n - 2 * U + 1, 2)]
            S.append(d["s"].astype(np.float32))
            A.append(d["a"].astype(np.float32))
            so += len(d["s"]); ao += len(d["a"])
            if "X" in d.files and len(d["X"]):
                BX.append(d["X"].astype(np.float32))
                BU.append(d["U"].astype(np.float32))
                BSC.append(np.full(len(d["X"]), j, np.int32))
        self.S = np.concatenate(S, axis=0)
        self.A = np.concatenate(A, axis=0)
        self.ST = np.stack(ST, axis=0)
        self.KP = _load_kpts(self.names, self.ST, shuf=shuf, seed=11)
        self.pw = np.array(pw, dtype=np.int32)
        self.BX = np.concatenate(BX, axis=0) if BX else np.zeros((0, 11, D2), np.float32)
        self.BU = np.concatenate(BU, axis=0) if BU else np.zeros((0, 20, 4), np.float32)
        self.BSC = np.concatenate(BSC, axis=0) if BSC else np.zeros(0, np.int32)
        # Index failing bundles (any object topples >= 45 deg or drops > 2 cm) for KC2 failure-enriched sampling
        if len(self.BX):
            ex_b = self.ST[self.BSC][:, :, 12] > 0.5
            o0 = self.BX[:, 0, :NO * 13].reshape(-1, NO, 13)
            o1 = self.BX[:, -1, :NO * 13].reshape(-1, NO, 13)
            t0, t1 = _tilt_np(o0), _tilt_np(o1)
            bf = (((t1 >= TOPPLE_DEG) & (t0 < TOPPLE_DEG))
                  | ((o1[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02))) & ex_b
            self.fail_idx = np.nonzero(bf.any(1))[0].astype(np.int32)
        else:
            self.fail_idx = np.zeros(0, np.int32)

        # Purely kinematic motion/interaction indices (ZERO failure taxonomy — works identically on any env/task)
        if len(self.pw):
            ps0, psc = self.pw[:, 0], self.pw[:, 2]
            po0 = self.S[ps0, :NO * 13].reshape(-1, NO, 13)
            po1 = self.S[ps0 + 2 * U, :NO * 13].reshape(-1, NO, 13)
            pex = self.ST[psc, :, 12] > 0.5
            pdp = np.linalg.norm(po1[..., :3] - po0[..., :3], axis=-1)
            pang = 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(po0[..., 3:7] * po1[..., 3:7], axis=-1)), 0.0, 1.0)))
            p_nmv = (((pdp > 0.002) | (pang > 2.0)) & pex).sum(1)
            self.pw_active = np.nonzero(p_nmv >= 1)[0].astype(np.int32)
            self.pw_rich = np.nonzero((p_nmv >= 2) | ((pang > 5.0) & pex).any(1))[0].astype(np.int32)
        else:
            self.pw_active = np.zeros(0, np.int32)
            self.pw_rich = np.zeros(0, np.int32)
        if len(self.BX):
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
        else:
            self.b_rich = np.zeros((0, 2), np.int32)

    def sample_batch(self, rng, enrich_fail=False, kin_balance=False):
        if kin_balance:
            # Purely kinematic regime-balanced batch (80 play + 48 bundle = 128; ZERO failure labels!)
            ip_u = rng.integers(len(self.pw), size=16)
            ip_a = self.pw_active[rng.integers(len(self.pw_active), size=32)]
            ip_r = self.pw_rich[rng.integers(len(self.pw_rich), size=32)]
            ip = np.concatenate([ip_u, ip_a, ip_r], axis=0)
            p = self.pw[ip]
            s0, a0, sc_p = p[:, 0], p[:, 1], p[:, 2]
            xp = self.S[s0]
            cmp = np.stack([self.A[a0 + j] for j in range(2 * U)], axis=1)
            tgp = np.stack([self.S[s0 + 2 * (j + 1)] for j in range(U)], axis=1)
            stp = self.ST[sc_p]
            kpp = self.KP[sc_p]

            ib_u = rng.integers(len(self.BX), size=16)
            tb_u = rng.integers(0, self.BX.shape[1] - U, size=16)
            ir = self.b_rich[rng.integers(len(self.b_rich), size=32)]
            ib = np.concatenate([ib_u, ir[:, 0]], axis=0)
            tb = np.concatenate([tb_u, ir[:, 1]], axis=0)
        else:
            n_play = 32 if enrich_fail else B_PLAY
            n_bund = 48 if enrich_fail else B_BUND
            n_fail = 48 if enrich_fail else 0

            ip = rng.integers(len(self.pw), size=n_play)
            p = self.pw[ip]
            s0, a0, sc_p = p[:, 0], p[:, 1], p[:, 2]
            xp = self.S[s0]
            cmp = np.stack([self.A[a0 + j] for j in range(2 * U)], axis=1)
            tgp = np.stack([self.S[s0 + 2 * (j + 1)] for j in range(U)], axis=1)
            stp = self.ST[sc_p]
            kpp = self.KP[sc_p]

            ib_u = rng.integers(len(self.BX), size=n_bund)
            if n_fail and len(self.fail_idx):
                ib_f = self.fail_idx[rng.integers(len(self.fail_idx), size=n_fail)]
                ib = np.concatenate([ib_u, ib_f], axis=0)
            else:
                ib = ib_u
            tb = rng.integers(0, self.BX.shape[1] - U, size=len(ib))
        xb = self.BX[ib, tb]
        cmb = np.stack([self.BU[ib, 2 * tb + j] for j in range(2 * U)], axis=1)
        tgb = np.stack([self.BX[ib, tb + 1 + j] for j in range(U)], axis=1)
        sc_b = self.BSC[ib]
        stb = self.ST[sc_b]
        kpb = self.KP[sc_b]

        x = np.concatenate([xp, xb], axis=0)
        cm = np.concatenate([cmp, cmb], axis=0)
        tg = np.concatenate([tgp, tgb], axis=0)
        st = np.concatenate([stp, stb], axis=0)
        kp = np.concatenate([kpp, kpb], axis=0)

        # Input noise (exact wm_v3 noise scales)
        B = len(x)
        xo = x[:, :NO * 13].reshape(B, NO, 13)
        xo[..., :3] += rng.normal(0.0, 0.0005, xo[..., :3].shape).astype(np.float32)
        xo[..., 7:13] += rng.normal(0.0, 0.01, xo[..., 7:13].shape).astype(np.float32)
        x[:, D1:D1 + 3] += rng.normal(0.0, 0.0005, (B, 3)).astype(np.float32)
        x[:, D1 + 7:D1 + 10] += rng.normal(0.0, 0.01, (B, 3)).astype(np.float32)

        # Per-object motion weight for extkpt arms (1.0 stationary, W_MOVE if object moves >2mm or tilts >2 deg)
        o_start = tg[:, 0, :NO * 13].reshape(B, NO, 13)
        o_end = tg[:, -1, :NO * 13].reshape(B, NO, 13)
        o_init = np.concatenate([xp, xb], axis=0)[:, :NO * 13].reshape(B, NO, 13)
        dp = np.linalg.norm(o_end[..., :3] - o_init[..., :3], axis=-1)
        dt = np.abs(_tilt_np(o_end) - _tilt_np(o_init))
        moved = ((dp > 0.002) | (dt > 2.0)).astype(np.float32)
        wobj = (1.0 + (W_MOVE - 1.0) * moved) * (st[..., 12] > 0.5).astype(np.float32)
        wobj = wobj / np.maximum(wobj.sum(axis=1, keepdims=True), 1.0)
        return mx.array(x), mx.array(cm), mx.array(tg), mx.array(st), mx.array(kp), mx.array(wobj)


def build_model(arm):
    if arm in ("base", "base_v2"):
        return BaseWM(d=128, layers=4)
    if arm in ("extkpt", "extkpt_shuf"):
        return ExtKptWM(d=128, layers=4, use_aa=False)
    if arm in ("extkpt_v2", "extkpt_v2_shuf", "extkpt_clean", "extkpt_clean_shuf", "extkpt_kin", "extkpt_kin_shuf"):
        return ExtKptWM(d=128, layers=4, use_aa=True)
    raise ValueError(f"unknown arm: {arm}")


def train(arm, out_path, steps, every=0, sc_dir=SC_DEFAULT):
    mx.random.seed(0)
    rng = np.random.default_rng(0)
    is_base = arm in ("base", "base_v2")
    shuf = arm.endswith("_shuf")
    enrich = arm in ("base_v2", "extkpt_v2", "extkpt_v2_shuf")
    kin_bal = arm in ("extkpt_kin", "extkpt_kin_shuf")
    weighted = not is_base
    D = DevData(sc_dir, shuf=shuf)
    model = build_model(arm)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in nn.utils.tree_flatten(model.parameters()))
    print(f"wm_mlx train arm={arm} scenes={len(D.names)} play_win={len(D.pw)} bundle_win={len(D.BX)} fail_win={len(D.fail_idx)} "
          f"pw_act={len(D.pw_active)} pw_rich={len(D.pw_rich)} b_rich={len(D.b_rich)} "
          f"params={n_params:,} steps={steps} enrich_fail={enrich} kin_balance={kin_bal} weighted={weighted}", flush=True)

    schedule = optim.cosine_decay(3e-4, max(steps, 1))
    opt = optim.AdamW(learning_rate=schedule, weight_decay=1e-4)

    def loss_fn(model, x, cm, tg, st, kp, wobj):
        ex = st[..., 12]
        ex_norm = ex / mx.maximum(mx.sum(ex, axis=1, keepdims=True), 1.0)
        w_use = wobj if weighted else ex_norm
        shape_code = None if is_base else model.encode_shape(kp, st)
        lo = mx.array(0.0)
        lh = mx.array(0.0)
        for u in range(U):
            if is_base:
                x = model.step(x, st, cm[:, 2 * u:2 * u + 2])
            else:
                x = model.step(x, st, cm[:, 2 * u:2 * u + 2], kp, shape_code)
            wu = 1.0 if u == 0 else 0.5
            lo = lo + mx.mean(mx.sum(state_err_per_obj(x, tg[:, u]) * w_use, axis=1)) * wu
            lh = lh + mx.mean(hand_err(x, tg[:, u])) * wu
        return lo + lh, (lo, lh)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, cm, tg, st, kp, wobj):
        (loss, (lo, lh)), grads = loss_and_grad(model, x, cm, tg, st, kp, wobj)
        # Global grad norm clip = 1.0
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        return loss, lo, lh

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(steps):
        batch = D.sample_batch(rng, enrich_fail=enrich, kin_balance=kin_bal)
        loss, lo, lh = step(*batch)
        mx.eval(loss, lo, lh, state)
        if it % 1000 == 0 or it == steps - 1:
            el = time.time() - t0
            ms = 1000.0 * el / max(it + 1, 1)
            print(f"step {it:5d}/{steps} loss={float(loss):.3f} obj={float(lo):.3f} hand={float(lh):.3f} "
                  f"ms/step={ms:.1f} wall_s={el:.0f}", flush=True)
        if every and (it + 1) % every == 0 and it + 1 < steps:
            ck = str(Path(out_path).with_name(f"{Path(out_path).stem}_s{it + 1}.safetensors"))
            model.save_weights(ck)
            ck_json = str(Path(out_path).with_name(f"fit_{Path(out_path).stem}_s{it + 1}.json"))
            print(f"CK {it + 1} {ck}", flush=True)
            fit(arm, ck, ck_json)
    model.save_weights(str(out_path))
    print(f"SAVED {out_path} wall_s={time.time() - t0:.1f}", flush=True)
    fit(arm, out_path, str(Path(out_path).with_name(f"fit_{Path(out_path).stem}.json")))


# ------------------------------------------------------------------------------------------------ Offline 9-site evaluation
def fit(arm, model_path, out_json):
    model = build_model(arm)
    model.load_weights(str(model_path))
    model.eval()
    is_base = arm in ("base", "base_v2")
    shuf = arm.endswith("_shuf")

    res = {}
    agg = {}
    for i, L in enumerate(SITES):
        d = np.load(SITE_DIR / f"{L}_held.npz")
        X, U_cmd, S = d["X"].astype(np.float32), d["U"].astype(np.float32), d["S"].astype(np.float32)
        f = d["fail"].astype(bool)
        kp1 = _load_kpts([L], S[:1], shuf=shuf, seed=1000 + i)[0]  # (8, 24, 3)
        kp_all = np.broadcast_to(kp1[None], (len(S), NO, NK, 3)).copy() * (S[..., 12:13] > 0.5)[..., None]

        # Batch rollout (chunk 256 for low RAM)
        preds = []
        for i0 in range(0, len(X), 256):
            sl = slice(i0, min(len(X), i0 + 256))
            x = mx.array(X[sl, 0])
            st = mx.array(S[sl])
            kp = mx.array(kp_all[sl])
            u_b = mx.array(U_cmd[sl])
            sc = None if is_base else model.encode_shape(kp, st)
            for t in range(X.shape[1] - 1):
                if is_base:
                    x = model.step(x, st, u_b[:, 2 * t:2 * t + 2])
                else:
                    x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc)
            mx.eval(x)
            preds.append(np.asarray(x))
        xn = np.concatenate(preds, axis=0)
        o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13)
        o1p = xn[:, :NO * 13].reshape(-1, NO, 13)
        o1t = X[:, -1, :NO * 13].reshape(-1, NO, 13)
        ex = S[:, :, 12] > 0.5
        t0 = _tilt_np(o0)
        nf = lambda o1: (((_tilt_np(o1) >= TOPPLE_DEG) & (t0 < TOPPLE_DEG))
                         | ((o1[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02))) & ex
        tf, pf = nf(o1t), nf(o1p)
        pw = pf.any(1)
        kinds = {r["slot"]: r["kind"] for r in json.load(open(SHAPE_DIR / f"{L}.json"))["objects"]}
        res[L] = {
            "windows": int(len(X)),
            "recall": round(float(pw[f].mean()), 4),
            "false alarms": round(float((~f[pw]).mean()), 4) if pw.any() else None,
        }
        for j in range(NO):
            k = kinds.get(j)
            if k:
                a = agg.setdefault(k, [0, 0, 0, 0])
                a[0] += int(tf[:, j].sum())
                a[1] += int((tf[:, j] & pf[:, j]).sum())
                a[2] += int((~tf[:, j] & pf[:, j]).sum())
                a[3] += int(ex[:, j].sum())

    r = {
        "arm": arm,
        "model": str(model_path),
        "per layout": res,
        "mean recall": round(float(np.mean([v["recall"] for v in res.values()])), 4),
        "mean false alarms": round(float(np.mean([v["false alarms"] for v in res.values() if v["false alarms"] is not None])), 4),
        "k-layout mean recall": round(float(np.mean([res[L]["recall"] for L in SITES if L[0] == "k"])), 4),
        "per object": {
            k: {
                "failures": a[0],
                "caught": a[1],
                "recall": round(a[1] / max(a[0], 1), 4),
                "false alarms per 1000 windows": round(1000 * a[2] / max(a[3], 1), 2),
            }
            for k, a in agg.items()
        },
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(r, indent=1))
    print(f"FIT {arm}:", json.dumps({k: v for k, v in r.items() if k != "per layout"}), flush=True)
    return r


def smoke():
    """Verify exact math (quat/mat roundtrip, Procrustes SO(3)), speed, and backward pass for all 3 arms."""
    # 1. Quat <-> Mat roundtrip + Polar Procrustes exactness
    q = mx.random.normal((64, 8, 4))
    q = q / mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True))
    q = mx.where(q[..., :1] < 0, -q, q)
    q2 = mat_to_quat(quat_to_mat(q))
    err_q = float(mx.max(mx.abs(q - q2)))
    assert err_q < 1e-5, f"quat roundtrip err={err_q}"

    dp0 = mx.zeros((16, 8, 6, 3))
    dx0, dR0 = polar_procrustes(dp0)
    err_id = float(mx.max(mx.abs(dR0 - mx.eye(3)))) + float(mx.max(mx.abs(dx0)))
    assert err_id < 1e-5, f"polar identity err={err_id}"

    dp1 = mx.random.normal((64, 8, 6, 3)) * 0.5
    _, dR1 = polar_procrustes(dp1)
    orth_err = float(mx.max(mx.abs(_mm3(dR1.swapaxes(-1, -2), dR1) - mx.eye(3))))
    assert orth_err < 1e-4, f"polar orthogonality err={orth_err}"
    print(f"MATH_OK: quat_roundtrip={err_q:.2e}, polar_id={err_id:.2e}, polar_orth={orth_err:.2e}", flush=True)

    # 2. Speed + forward/backward smoke on real k05_held data for base & extkpt
    d = np.load(SITE_DIR / "k05_held.npz")
    B = 128
    x = mx.array(d["X"][:B, 0].astype(np.float32))
    cm = mx.array(d["U"][:B, :8].astype(np.float32))
    tg = mx.array(d["X"][:B, 1:5].astype(np.float32))
    st = mx.array(d["S"][:B].astype(np.float32))
    kp1 = np.load(KDIR / "k05.npz")["kpts"].astype(np.float32)
    kp = mx.array(np.broadcast_to(kp1[None], (B, NO, NK, 3)).copy())
    wobj = st[..., 12] / mx.maximum(mx.sum(st[..., 12], axis=1, keepdims=True), 1.0)

    for arm in ("base", "extkpt"):
        model = build_model(arm)
        opt = optim.AdamW(3e-4, weight_decay=1e-4)
        mx.eval(model.parameters())

        def lfn(model, x, cm, tg, st, kp, wobj):
            sc = model.encode_shape(kp, st) if arm != "base" else None
            lo = mx.array(0.0); lh = mx.array(0.0)
            for u in range(U):
                x = model.step(x, st, cm[:, 2 * u:2 * u + 2]) if arm == "base" else model.step(x, st, cm[:, 2 * u:2 * u + 2], kp, sc)
                wu = 1.0 if u == 0 else 0.5
                lo = lo + mx.mean(mx.sum(state_err_per_obj(x, tg[:, u]) * wobj, axis=1)) * wu
                lh = lh + mx.mean(hand_err(x, tg[:, u])) * wu
            return lo + lh

        lg = nn.value_and_grad(model, lfn)
        state = [model.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def stp(x, cm, tg, st, kp, wobj):
            loss, grads = lg(model, x, cm, tg, st, kp, wobj)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            return loss

        for i in range(15):
            if i == 5:
                mx.eval(state); t0 = time.time()
            l = stp(x, cm, tg, st, kp, wobj)
            mx.eval(l, state)
        dt = (time.time() - t0) / 10
        assert np.isfinite(float(l)), f"NaN loss in {arm}"
        print(f"SMOKE_OK {arm:8s}: loss={float(l):.2f} | {dt*1000:5.1f} ms/step (20k steps = {20000*dt/60:.1f} min)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        smoke()
    elif a[0] == "train":
        train(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else 0)
    elif a[0] == "fit":
        fit(a[1], a[2], a[3])
    else:
        raise SystemExit(f"unknown cmd: {a[0]}")
