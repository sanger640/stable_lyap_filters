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


def quat_conj(q):
    return mx.concatenate([q[..., :1], -q[..., 1:4]], axis=-1)


def quat_to_aa(dq):
    """Exact smooth inverse of aa_to_quat: unit quat (..., 4) -> axis-angle (..., 3) in [-pi, pi]."""
    dq = dq / mx.maximum(mx.sqrt(mx.sum(dq * dq, axis=-1, keepdims=True)), 1e-8)
    dq = mx.where(dq[..., :1] < 0.0, -dq, dq)
    v = dq[..., 1:4]
    vn = mx.sqrt(mx.sum(v * v, axis=-1, keepdims=True) + 1e-12)
    ang = 2.0 * mx.arctan2(vn, mx.maximum(dq[..., :1], 1e-8))
    return v * (ang / vn)


def target_delta_norm(x_cur, x_next):
    """Exact ground-truth object state delta in ExtKptWM(use_aa=True) output units -> (B, NO, 12)."""
    B = x_cur.shape[0]
    oc = x_cur[:, :NO * 13].reshape(B, NO, 13)
    on = x_next[:, :NO * 13].reshape(B, NO, 13)
    dx_n = (on[..., :3] - oc[..., :3]) / 0.01
    aa_n = quat_to_aa(quat_mul(on[..., 3:7], quat_conj(oc[..., 3:7]))) / 0.1
    lv_n = on[..., 7:10] / 0.1
    av_n = on[..., 10:13] / 2.0
    return mx.concatenate([dx_n, aa_n, lv_n, av_n], axis=-1)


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


class ResidualFlowHead(nn.Module):
    """Cross-object conditional Rectified Flow head (x1-parameterized) over 12-dim object state residuals.
    Predicts clean residual endpoint r1_hat = f(r_tau, tau | h_obj, out_det, obj_bias).
    Zero-initialized output ensures exact equivalence to deterministic ExtKptWM at step 0 and exact 0 on deterministic states."""

    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.t1 = nn.Linear(32, d)
        self.t2 = nn.Linear(d, 3 * d)  # (t_add, film_scale, film_shift)
        self.inp = nn.Linear(12 + d + 12, d)
        self.blk = SDPAEdgeBlock(d, 4)
        self.norm = nn.LayerNorm(d)
        self.o1 = nn.Linear(d, d)
        self.o2 = nn.Linear(d, 12)
        # Zero-init final projection so r1_hat = 0 at init
        self.o2.weight = mx.zeros_like(self.o2.weight)
        self.o2.bias = mx.zeros_like(self.o2.bias)
        self.freqs = mx.exp(mx.arange(16, dtype=mx.float32) * (-np.log(1000.0) / 15.0)) * (2.0 * np.pi)

    def _tau_emb(self, tau):
        # tau: (B, 1, 1) -> (B, 1, 32)
        ang = tau * self.freqs[None, None, :]
        te = mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=-1)
        return self.t2(nn.gelu(self.t1(te)))  # (B, 1, 3*d)

    def __call__(self, r_tau, tau, h_obj, out_det, obj_bias, ex):
        t3 = self._tau_emb(tau)
        t_add, f_scale, f_shift = t3[..., :self.d], t3[..., self.d:2 * self.d], t3[..., 2 * self.d:]
        h = self.inp(mx.concatenate([r_tau, h_obj, out_det], axis=-1)) + t_add
        h = self.blk(h, obj_bias)
        h = self.norm(h) * (1.0 + f_scale) + f_shift
        return self.o2(nn.gelu(self.o1(h))) * ex

    def sample_residual(self, h_obj, out_det, obj_bias, ex, n_steps=4, r_init=None, temp=1.0):
        B = h_obj.shape[0]
        r = (mx.random.normal(out_det.shape) * temp if r_init is None else r_init) * ex
        dt = 1.0 / n_steps
        for s in range(n_steps):
            tau_val = s * dt
            tau = mx.full((B, 1, 1), tau_val, dtype=mx.float32)
            r1_hat = self(r, tau, h_obj, out_det, obj_bias, ex)
            alpha = dt / max(1.0 - tau_val, 1e-6)
            r = (1.0 - alpha) * r + alpha * r1_hat
        return mx.clip(r, -12.0, 12.0) * ex


class ExtKptFlowWM(ExtKptWM):
    """ExtKptWM(use_aa=True) + cross-object residual conditional flow-matching head (KC7)."""

    def __init__(self, d=128, layers=4):
        super().__init__(d=d, layers=layers, use_aa=True)
        self.flow_head = ResidualFlowHead(d=d)

    def _backbone(self, x, st, cmd2, kpts, shape_code=None):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        tg, grip = x[:, NO * 13:NO * 13 + 3], x[:, NO * 13 + 3:NO * 13 + 4]
        hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]
        C = self.C

        if shape_code is None:
            shape_code = self.encode_shape(kpts, st)
        obj_c, edge_ij = swept_contact_features(x, st, kpts, cmd2)

        phys = mx.concatenate([st[..., 6:9] / 0.02, st[..., 9:10] / 0.05, st[..., 11:13]], axis=-1)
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

        eb = self.eb2(nn.gelu(self.eb1(edge_ij))).transpose(0, 3, 1, 2)  # (B, 4, NO, NO)
        zeros_row = mx.zeros((B, 4, 1, NO), dtype=eb.dtype)
        zeros_col = mx.zeros((B, 4, NO + 1, 1), dtype=eb.dtype)
        bias = mx.concatenate([zeros_col, mx.concatenate([zeros_row, eb], axis=2)], axis=3)
        pad = mx.concatenate([mx.zeros((B, 1), dtype=mx.bool_), st[..., 12] < 0.5], axis=1)
        bias = mx.where(pad[:, None, None, :], -1e9, bias)
        obj_pad = st[..., 12] < 0.5
        obj_bias = mx.where(obj_pad[:, None, None, :], -1e9, eb)

        for blk in self.blocks:
            h = blk(h, bias)
        h_obj = h[:, 1:]
        out_det = self.ho2(nn.gelu(self.ho1(h_obj)))
        oh = self.hh2(nn.gelu(self.hh1(h[:, 0])))
        return out_det, oh, h_obj, obj_bias

    def _apply_step(self, x, st, cmd2, out, oh):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        pos = o[..., :3] + out[..., 0:3] * 0.01
        q = quat_mul(aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7])
        q = q / mx.maximum(mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)), 1e-8)
        q = mx.where(q[..., :1] < 0.0, -q, q)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0
        ex = st[..., 12:13]
        o2 = mx.concatenate([pos, q, lv, av], axis=-1) * ex + o * (1.0 - ex)

        hp2 = hp + oh[:, 0:3] * 0.01
        hq2 = quat_mul(aa_to_quat(oh[:, 3:6] * 0.1), hq)
        hq2 = hq2 / mx.maximum(mx.sqrt(mx.sum(hq2 * hq2, axis=-1, keepdims=True)), 1e-8)
        hq2 = mx.where(hq2[:, :1] < 0.0, -hq2, hq2)
        hv2 = oh[:, 6:9] * 0.1
        fg2 = mx.clip(fg + oh[:, 9:10] * 0.01, 0.0, 0.085)
        return mx.concatenate([o2.reshape(B, NO * 13), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, hv2, fg2], axis=1)

    def step(self, x, st, cmd2, kpts, shape_code=None, sample_flow=False, n_flow_steps=4, r_init=None, temp=1.0):
        out_det, oh, h_obj, obj_bias = self._backbone(x, st, cmd2, kpts, shape_code)
        if sample_flow:
            ex = st[..., 12:13]
            r = self.flow_head.sample_residual(h_obj, out_det, obj_bias, ex, n_steps=n_flow_steps, r_init=r_init, temp=temp)
            out = out_det + r
        else:
            out = out_det
        return self._apply_step(x, st, cmd2, out, oh)

    def step_with_aux(self, x, st, cmd2, kpts, shape_code=None):
        out_det, oh, h_obj, obj_bias = self._backbone(x, st, cmd2, kpts, shape_code)
        x_next = self._apply_step(x, st, cmd2, out_det, oh)
        return x_next, out_det, h_obj, obj_bias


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
    if arm in ("extkpt_flow", "extkpt_flow_shuf", "extkpt_flow_corr", "extkpt_flow_corr_shuf"):
        return ExtKptFlowWM(d=128, layers=4)
    raise ValueError(f"unknown arm: {arm}")


FM_WEIGHTS = mx.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=mx.float32)
FM_LAMBDA = 0.25


def train(arm, out_path, steps, every=0, sc_dir=SC_DEFAULT):
    mx.random.seed(0)
    rng = np.random.default_rng(0)
    is_base = arm in ("base", "base_v2")
    is_flow = arm in ("extkpt_flow", "extkpt_flow_shuf", "extkpt_flow_corr", "extkpt_flow_corr_shuf")
    is_corr = arm in ("extkpt_flow_corr", "extkpt_flow_corr_shuf")
    shuf = arm.endswith("_shuf")
    enrich = arm in ("base_v2", "extkpt_v2", "extkpt_v2_shuf")
    kin_bal = arm in ("extkpt_kin", "extkpt_kin_shuf", "extkpt_flow", "extkpt_flow_shuf", "extkpt_flow_corr", "extkpt_flow_corr_shuf")
    weighted = not is_base
    D = DevData(sc_dir, shuf=shuf)
    model = build_model(arm)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in nn.utils.tree_flatten(model.parameters()))
    print(f"wm_mlx train arm={arm} scenes={len(D.names)} play_win={len(D.pw)} bundle_win={len(D.BX)} fail_win={len(D.fail_idx)} "
          f"pw_act={len(D.pw_active)} pw_rich={len(D.pw_rich)} b_rich={len(D.b_rich)} "
          f"params={n_params:,} steps={steps} enrich_fail={enrich} kin_balance={kin_bal} weighted={weighted} flow={is_flow} corr={is_corr}", flush=True)

    schedule = optim.cosine_decay(3e-4, max(steps, 1))
    opt = optim.AdamW(learning_rate=schedule, weight_decay=1e-4)

    if is_flow:
        def loss_fn(model, x, cm, tg, st, kp, wobj, tau_all, r0_all):
            ex = st[..., 12]
            ex_norm = ex / mx.maximum(mx.sum(ex, axis=1, keepdims=True), 1.0)
            ex_1 = st[..., 12:13]
            shape_code = model.encode_shape(kp, st)
            lo = mx.array(0.0)
            lh = mx.array(0.0)
            lfm = mx.array(0.0)
            for u in range(U):
                x_prev = x
                x, out_det, h_obj, obj_bias = model.step_with_aux(x_prev, st, cm[:, 2 * u:2 * u + 2], kp, shape_code)
                wu = 1.0 if u == 0 else 0.5
                lo = lo + mx.mean(mx.sum(state_err_per_obj(x, tg[:, u]) * wobj, axis=1)) * wu
                lh = lh + mx.mean(hand_err(x, tg[:, u])) * wu
                # Residual Rectified Flow target r1 = target_delta(x_prev, tg_u) - stop_grad(out_det)
                r1 = mx.clip(mx.stop_gradient(target_delta_norm(x_prev, tg[:, u]) - out_det), -15.0, 15.0) * ex_1
                tau = tau_all[u]
                r0 = r0_all[u] * ex_1
                r_tau = (1.0 - tau) * r0 + tau * r1
                if is_corr:
                    # KC7b: isolate backbone (stop_grad h_obj & obj_bias) + uniform ex_norm pressure on stationary objects
                    r1_hat = model.flow_head(r_tau, tau, mx.stop_gradient(h_obj), mx.stop_gradient(out_det), mx.stop_gradient(obj_bias), ex_1)
                    fm_w_obj = ex_norm
                else:
                    r1_hat = model.flow_head(r_tau, tau, h_obj, mx.stop_gradient(out_det), obj_bias, ex_1)
                    fm_w_obj = wobj
                fm_per_obj = mx.sum(((r1_hat - r1) ** 2) * FM_WEIGHTS[None, None, :], axis=-1)
                lfm = lfm + mx.mean(mx.sum(fm_per_obj * fm_w_obj, axis=1)) * wu
            return lo + lh + FM_LAMBDA * lfm, (lo, lh, lfm)

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, cm, tg, st, kp, wobj, tau_all, r0_all):
            (loss, (lo, lh, lfm)), grads = loss_and_grad(model, x, cm, tg, st, kp, wobj, tau_all, r0_all)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            return loss, lo, lh, lfm
    else:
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
        if is_flow:
            B_cur = batch[0].shape[0]
            if is_corr:
                # Trajectory-shared logit-normal tau and shared initial noise r0 across all U rollout steps
                z_tau = rng.normal(0.0, 1.0, (1, B_cur, 1, 1)).astype(np.float32)
                tau_all = mx.array(np.broadcast_to(1.0 / (1.0 + np.exp(-z_tau)), (U, B_cur, 1, 1)).copy().astype(np.float32))
                r0_one = rng.normal(0.0, 1.0, (1, B_cur, NO, 12)).astype(np.float32)
                r0_all = mx.array(np.broadcast_to(r0_one, (U, B_cur, NO, 12)).copy().astype(np.float32))
            else:
                z_tau = rng.normal(0.0, 1.0, (U, B_cur, 1, 1)).astype(np.float32)
                tau_all = mx.array((1.0 / (1.0 + np.exp(-z_tau))).astype(np.float32))
                r0_all = mx.array(rng.normal(0.0, 1.0, (U, B_cur, NO, 12)).astype(np.float32))
            loss, lo, lh, lfm = step(*batch, tau_all, r0_all)
            mx.eval(loss, lo, lh, lfm, state)
        else:
            loss, lo, lh = step(*batch)
            lfm = mx.array(0.0)
            mx.eval(loss, lo, lh, state)
        if it % 1000 == 0 or it == steps - 1:
            el = time.time() - t0
            ms = 1000.0 * el / max(it + 1, 1)
            extra = f" fm={float(lfm):.3f}" if is_flow else ""
            print(f"step {it:5d}/{steps} loss={float(loss):.3f} obj={float(lo):.3f} hand={float(lh):.3f}{extra} "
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


def _auroc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    s_sorted = y_score[order]
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_flow(arm, model_path, out_json, k_copies=8, n_flow_steps=4, corr=None, temp=None):
    """Evaluate ExtKptFlowWM in det (K=1, with max-tilt AUROC) and K=8 stochastic flow modes across all 9 held-out site layouts."""
    model = build_model(arm)
    model.load_weights(str(model_path))
    model.eval()
    shuf = arm.endswith("_shuf")
    if corr is None:
        corr = arm in ("extkpt_flow_corr", "extkpt_flow_corr_shuf")
    if temp is None:
        temp = 0.5 if corr else 1.0
    mx.random.seed(42)

    modes = ("det", "single_mean", "vote_1", "vote_2", "vote_4", "vote_6")
    res_m = {m: {} for m in modes}
    agg_m = {m: {} for m in modes}
    auroc_all_y, auroc_all_s, auroc_det_s = [], [], []
    tilt_audit = {"det": {"prim": [], "mesh": []}, "flow_max": {"prim": [], "mesh": []}, "flow_copy": {"prim": [], "mesh": []}}

    for i, L in enumerate(SITES):
        d = np.load(SITE_DIR / f"{L}_held.npz")
        X, U_cmd, S = d["X"].astype(np.float32), d["U"].astype(np.float32), d["S"].astype(np.float32)
        f = d["fail"].astype(bool)
        kp1 = _load_kpts([L], S[:1], shuf=shuf, seed=1000 + i)[0]
        kp_all = np.broadcast_to(kp1[None], (len(S), NO, NK, 3)).copy() * (S[..., 12:13] > 0.5)[..., None]

        # 1. Deterministic rollout (K=1)
        preds_det = []
        for i0 in range(0, len(X), 256):
            sl = slice(i0, min(len(X), i0 + 256))
            x = mx.array(X[sl, 0]); st = mx.array(S[sl]); kp = mx.array(kp_all[sl]); u_b = mx.array(U_cmd[sl])
            sc = model.encode_shape(kp, st)
            for t in range(X.shape[1] - 1):
                x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc, sample_flow=False)
            mx.eval(x)
            preds_det.append(np.asarray(x))
        xn_det = np.concatenate(preds_det, axis=0)

        # 2. Stochastic flow rollouts (K=8 copies batched in parallel)
        preds_k = []
        chunk = 64  # 64 * 8 = 512 parallel rollouts on M5 GPU
        for i0 in range(0, len(X), chunk):
            sl = slice(i0, min(len(X), i0 + chunk))
            bs = sl.stop - sl.start
            x = mx.repeat(mx.array(X[sl, 0]), k_copies, axis=0)
            st = mx.repeat(mx.array(S[sl]), k_copies, axis=0)
            kp = mx.repeat(mx.array(kp_all[sl]), k_copies, axis=0)
            u_b = mx.repeat(mx.array(U_cmd[sl]), k_copies, axis=0)
            sc = model.encode_shape(kp, st)
            z_fixed = mx.random.normal((bs * k_copies, NO, 12)) * temp if corr else None
            for t in range(X.shape[1] - 1):
                x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc, sample_flow=True,
                               n_flow_steps=n_flow_steps, r_init=z_fixed, temp=temp)
            mx.eval(x)
            preds_k.append(np.asarray(x).reshape(bs, k_copies, -1))
        xn_k = np.concatenate(preds_k, axis=0)  # (N, K, D2)

        o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13)
        o1t = X[:, -1, :NO * 13].reshape(-1, NO, 13)
        o1_det = xn_det[:, :NO * 13].reshape(-1, NO, 13)
        o1_k = xn_k[..., :NO * 13].reshape(-1, k_copies, NO, 13)
        ex = S[:, :, 12] > 0.5
        t0 = _tilt_np(o0)
        nf1 = lambda o1: (((_tilt_np(o1) >= TOPPLE_DEG) & (t0 < TOPPLE_DEG))
                          | ((o1[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02))) & ex
        tf = nf1(o1t)  # (N, NO)
        pf_det = nf1(o1_det)  # (N, NO)

        # Deterministic max-tilt score for apples-to-apples AUROC
        t_det = _tilt_np(o1_det)
        drop_det = (o1_det[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02) & ex
        eff_det = np.where((t0 < TOPPLE_DEG) & ex, np.where(drop_det, 90.0, t_det), 0.0)
        auroc_det_s.append(eff_det.max(axis=1))

        # Per-copy failures: (N, K, NO)
        t_k = _tilt_np(o1_k)  # (N, K, NO)
        pf_k = (((t_k >= TOPPLE_DEG) & (t0[:, None, :] < TOPPLE_DEG))
                | ((o1_k[..., 2] < TABLE_Z - 0.02) & (o0[:, None, :, 2] >= TABLE_Z - 0.02))) & ex[:, None, :]
        pw_k = pf_k.any(2)  # (N, K)
        n_fail_win = pw_k.sum(1)  # (N,)
        n_fail_obj = pf_k.sum(1)  # (N, NO)

        auroc_all_y.append(f)
        auroc_all_s.append(n_fail_win / float(k_copies))

        kinds = {r["slot"]: r["kind"] for r in json.load(open(SHAPE_DIR / f"{L}.json"))["objects"]}
        t_k_max = t_k.max(axis=1)  # (N, NO)
        for j in range(NO):
            k = kinds.get(j)
            if k:
                key_k = "prim" if k == "primitive" else "mesh"
                m_tf = tf[:, j]
                if m_tf.any():
                    tilt_audit["det"][key_k].append(t_det[m_tf, j])
                    tilt_audit["flow_max"][key_k].append(t_k_max[m_tf, j])
                    tilt_audit["flow_copy"][key_k].append(t_k[m_tf, :, j].reshape(-1))

        # Record metrics for det + vote_1/2/4/6 + single_mean
        mode_preds = {
            "det": (pf_det.any(1), pf_det),
            "vote_1": (n_fail_win >= 1, n_fail_obj >= 1),
            "vote_2": (n_fail_win >= 2, n_fail_obj >= 2),
            "vote_4": (n_fail_win >= 4, n_fail_obj >= 4),
            "vote_6": (n_fail_win >= 6, n_fail_obj >= 6),
        }
        for m, (pw, pf) in mode_preds.items():
            res_m[m][L] = {
                "windows": int(len(X)),
                "recall": round(float(pw[f].mean()), 4),
                "false alarms": round(float((~f[pw]).mean()), 4) if pw.any() else None,
            }
            for j in range(NO):
                k = kinds.get(j)
                if k:
                    a = agg_m[m].setdefault(k, [0, 0, 0, 0])
                    a[0] += int(tf[:, j].sum())
                    a[1] += int((tf[:, j] & pf[:, j]).sum())
                    a[2] += int((~tf[:, j] & pf[:, j]).sum())
                    a[3] += int(ex[:, j].sum())

        # single_mean: average recall/FA across the K independent copies
        recs_k = [float(pw_k[f, c].mean()) for c in range(k_copies)]
        fas_k = [float((~f[pw_k[:, c]]).mean()) for c in range(k_copies) if pw_k[:, c].any()]
        res_m["single_mean"][L] = {
            "windows": int(len(X)),
            "recall": round(float(np.mean(recs_k)), 4),
            "false alarms": round(float(np.mean(fas_k)), 4) if fas_k else None,
        }
        for j in range(NO):
            k = kinds.get(j)
            if k:
                a = agg_m["single_mean"].setdefault(k, [0, 0, 0, 0])
                a[0] += int(tf[:, j].sum()) * k_copies
                a[1] += int((tf[:, None, j] & pf_k[:, :, j]).sum())
                a[2] += int((~tf[:, None, j] & pf_k[:, :, j]).sum())
                a[3] += int(ex[:, j].sum()) * k_copies

    def _summarize(m):
        res = res_m[m]
        agg = agg_m[m]
        return {
            "mean recall": round(float(np.mean([v["recall"] for v in res.values()])), 4),
            "mean false alarms": round(float(np.mean([v["false alarms"] for v in res.values() if v["false alarms"] is not None])), 4),
            "k-layout mean recall": round(float(np.mean([res[L]["recall"] for L in SITES if L[0] == "k"])), 4),
            "per object": {
                k: {
                    "failures": a[0] // (k_copies if m == "single_mean" else 1),
                    "caught": round(a[1] / (k_copies if m == "single_mean" else 1), 1),
                    "recall": round(a[1] / max(a[0], 1), 4),
                    "false alarms per 1000 windows": round(1000 * a[2] / max(a[3], 1), 2),
                }
                for k, a in agg.items()
            },
            "per layout": res,
        }

    def _tilt_stats(arrs):
        v = np.concatenate(arrs) if arrs else np.zeros(1)
        missed = v[v < TOPPLE_DEG]
        return {
            "med_deg": round(float(np.median(v)), 1),
            "pct_ge45": round(float((v >= TOPPLE_DEG).mean()), 4),
            "missed_damped_10_44_frac": round(float(((missed >= 10.0) & (missed < TOPPLE_DEG)).mean()), 4) if len(missed) else 0.0,
        }

    r = {
        "arm": arm,
        "model": str(model_path),
        "k_copies": k_copies,
        "n_flow_steps": n_flow_steps,
        "corr": corr,
        "temp": temp,
        "auroc_det_maxtilt": round(_auroc_np(np.concatenate(auroc_all_y), np.concatenate(auroc_det_s)), 4),
        "auroc_nfail_pooled": round(_auroc_np(np.concatenate(auroc_all_y), np.concatenate(auroc_all_s)), 4),
        "tilt_audit_true_failures": {
            mode: {kk: _tilt_stats(tilt_audit[mode][kk]) for kk in ("prim", "mesh")}
            for mode in ("det", "flow_copy", "flow_max")
        },
        "modes": {m: _summarize(m) for m in modes},
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(r, indent=1))
    compact = {
        "corr": corr,
        "temp": temp,
        "auroc_det": r["auroc_det_maxtilt"],
        "auroc_flow": r["auroc_nfail_pooled"],
        "tilt": r["tilt_audit_true_failures"],
        **{m: {k: v for k, v in r["modes"][m].items() if k != "per layout"} for m in modes},
    }
    print(f"FIT_FLOW {arm}:", json.dumps(compact), flush=True)
    return r


# ------------------------------------------------------------------------------------------------ Offline 9-site evaluation
def fit(arm, model_path, out_json):
    if arm in ("extkpt_flow", "extkpt_flow_shuf", "extkpt_flow_corr", "extkpt_flow_corr_shuf"):
        return fit_flow(arm, model_path, out_json)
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


def smoke_flow():
    """Verify quat_to_aa exactness, target_delta_norm reconstruction, zero-init flow residual, and extkpt_flow speed on M5."""
    mx.random.seed(0)
    # 1. quat_to_aa inverse exactness
    q1 = mx.random.normal((64, 8, 4))
    q1 = q1 / mx.sqrt(mx.sum(q1 * q1, axis=-1, keepdims=True))
    q2 = mx.random.normal((64, 8, 4))
    q2 = q2 / mx.sqrt(mx.sum(q2 * q2, axis=-1, keepdims=True))
    q2 = mx.where(q2[..., :1] < 0, -q2, q2)
    dq = quat_mul(q2, quat_conj(q1))
    aa = quat_to_aa(dq)
    q2_rec = quat_mul(aa_to_quat(aa), q1)
    q2_rec = mx.where(q2_rec[..., :1] < 0, -q2_rec, q2_rec)
    err_aa = float(mx.max(mx.abs(q2 - q2_rec)))
    assert err_aa < 1e-5, f"quat_to_aa err={err_aa}"

    # 2. target_delta_norm exact reconstruction on real k05_held states
    d = np.load(SITE_DIR / "k05_held.npz")
    B = 128
    x = mx.array(d["X"][:B, 0].astype(np.float32))
    x1 = mx.array(d["X"][:B, 1].astype(np.float32))
    cm = mx.array(d["U"][:B, :8].astype(np.float32))
    tg = mx.array(d["X"][:B, 1:5].astype(np.float32))
    st = mx.array(d["S"][:B].astype(np.float32))
    kp1 = np.load(KDIR / "k05.npz")["kpts"].astype(np.float32)
    kp = mx.array(np.broadcast_to(kp1[None], (B, NO, NK, 3)).copy())
    wobj = st[..., 12] / mx.maximum(mx.sum(st[..., 12], axis=1, keepdims=True), 1.0)

    model = build_model("extkpt_flow")
    mx.eval(model.parameters())
    delta_gt = target_delta_norm(x, x1)
    oh_zero = mx.zeros((B, 10), dtype=mx.float32)
    x1_rec = model._apply_step(x, st, cm[:, :2], delta_gt, oh_zero)
    rec_err = float(mx.mean(mx.sum(state_err_per_obj(x1_rec, x1) * wobj, axis=1)))
    assert rec_err < 1e-4, f"target_delta_norm rec_err={rec_err}"

    # 3. Zero-init flow head gives exact zero residual
    sc = model.encode_shape(kp, st)
    out_det, _, h_obj, obj_bias = model._backbone(x, st, cm[:, :2], kp, sc)
    r_init = model.flow_head.sample_residual(h_obj, out_det, obj_bias, st[..., 12:13], n_steps=4)
    err_zero = float(mx.max(mx.abs(r_init)))
    assert err_zero < 1e-6, f"zero-init flow residual={err_zero}"
    print(f"FLOW_MATH_OK: quat_to_aa={err_aa:.2e}, delta_rec_err={rec_err:.2e}, zero_init={err_zero:.2e}", flush=True)

    # 4. Compiled training step speed + finite gradients
    opt = optim.AdamW(3e-4, weight_decay=1e-4)
    n_params = sum(p.size for _, p in nn.utils.tree_flatten(model.parameters()))

    def lfn(model, x, cm, tg, st, kp, wobj, tau_all, r0_all):
        ex_1 = st[..., 12:13]
        sc = model.encode_shape(kp, st)
        lo = mx.array(0.0); lh = mx.array(0.0); lfm = mx.array(0.0)
        for u in range(U):
            xp = x
            x, od, ho, ob = model.step_with_aux(xp, st, cm[:, 2 * u:2 * u + 2], kp, sc)
            wu = 1.0 if u == 0 else 0.5
            lo = lo + mx.mean(mx.sum(state_err_per_obj(x, tg[:, u]) * wobj, axis=1)) * wu
            lh = lh + mx.mean(hand_err(x, tg[:, u])) * wu
            r1 = mx.clip(mx.stop_gradient(target_delta_norm(xp, tg[:, u]) - od), -15.0, 15.0) * ex_1
            tau = tau_all[u]; r0 = r0_all[u] * ex_1
            r1h = model.flow_head((1.0 - tau) * r0 + tau * r1, tau, ho, mx.stop_gradient(od), ob, ex_1)
            lfm = lfm + mx.mean(mx.sum(mx.sum(((r1h - r1) ** 2) * FM_WEIGHTS[None, None, :], axis=-1) * wobj, axis=1)) * wu
        return lo + lh + FM_LAMBDA * lfm

    lg = nn.value_and_grad(model, lfn)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def stp(x, cm, tg, st, kp, wobj, tau_all, r0_all):
        loss, grads = lg(model, x, cm, tg, st, kp, wobj, tau_all, r0_all)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        return loss

    rng = np.random.default_rng(0)
    for i in range(15):
        if i == 5:
            mx.eval(state); t0 = time.time()
        z_t = rng.normal(0.0, 1.0, (U, B, 1, 1)).astype(np.float32)
        ta = mx.array((1.0 / (1.0 + np.exp(-z_t))).astype(np.float32))
        r0a = mx.array(rng.normal(0.0, 1.0, (U, B, NO, 12)).astype(np.float32))
        l = stp(x, cm, tg, st, kp, wobj, ta, r0a)
        mx.eval(l, state)
    dt = (time.time() - t0) / 10
    assert np.isfinite(float(l)), "NaN loss in extkpt_flow"
    print(f"FLOW_TRAIN_OK: params={n_params:,} loss={float(l):.2f} | {dt*1000:.1f} ms/step (15k steps = {15000*dt/60:.1f} min)", flush=True)

    # 5. K=8 10-step rollout speed test
    t1 = time.time()
    x_k = mx.repeat(x[:64], 8, axis=0)
    st_k = mx.repeat(st[:64], 8, axis=0)
    kp_k = mx.repeat(kp[:64], 8, axis=0)
    u_k = mx.repeat(mx.array(d["U"][:64].astype(np.float32)), 8, axis=0)
    sc_k = model.encode_shape(kp_k, st_k)
    for t in range(10):
        x_k = model.step(x_k, st_k, u_k[:, 2 * t:2 * t + 2], kp_k, sc_k, sample_flow=True, n_flow_steps=4)
    mx.eval(x_k)
    print(f"FLOW_EVAL_OK: 64x8=512 x 10-step flow rollouts in {(time.time() - t1):.2f} s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        smoke()
    elif a[0] == "smoke_flow":
        smoke_flow()
    elif a[0] == "train":
        train(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else 0)
    elif a[0] == "fit":
        fit(a[1], a[2], a[3])
    else:
        raise SystemExit(f"unknown cmd: {a[0]}")
