"""Fig. 1 v2 for the RSS Stage 1 abstract (user 2026-11-27: figures "much better and clearer", method figure in a deep-learning style with real
data, cleaner renders, less text, no occluded views, a clear edit panel). Replaces eval/paper_fig1.py's figure (kept as the previous version).
  (a) one episode, two runs (recorded qpos of the headline videos, clean renders): policy alone vs policy + filter mid-episode and at the end
  (b) the filter at one decision (the filter's first edit while lowering, re-run by eval/paper_copies.py), in two lanes:
      1 when to imagine: now -> critic -> gate Q(s, a_pi) > 0.9 V(s)? -> yes: robot
      2 what is safe: no -> 8 imagined copies of the policy's move (real end states; red frame = new failure) -> the edit, to scale in a side
        view (the held block now, after the policy's move and after the edit) -> the same 8 copies with the edit (green = none) -> robot
usage: source scripts/best_filter_env.sh; MUJOCO_GL=egl [FIG1_SCENE=B|E|h17] python eval/paper_fig1v2.py <scratch dir with hl/*_{policy,chunk}.pkl>
       -> results/pnp/paper_figs/fig1.{pdf,png}; the recorded states used are copied to results/pnp/paper_figs/fig1_states_<spec>.npz"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/pnp/paper_figs"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUE, GREEN, RED = "#2a78d6", "#1baf7a", "#d03b3b"
# candidate episodes (FIG1_SCENE): recorded runs (scratch hl/<src>_{policy,chunk}.pkl), the frame shown mid-episode (0.1 s per frame),
# cameras (azimuth, elevation, distance around the placement spot) for (a) and for the thumbnails
SCENES = {"E": dict(spec="E:140018", src="fresh", fr=62, p0=44, p1=90, cam_a=(150.0, -20.0, 0.40), cam_c=(150.0, -20.0, 0.27)),
          "h17": dict(spec="h17:140000", src="ho", fr=62, p0=40, p1=90, cam_a=(120.0, -35.0, 0.45), cam_c=(120.0, -35.0, 0.36)),
          "B": dict(spec="B:140002", src="fresh", fr=62, p0=48, p1=90, cam_a=(90.0, -22.0, 0.40), cam_c=(90.0, -22.0, 0.30))}   # side view: block and neighbour side by side
SC = SCENES[os.environ.get("FIG1_SCENE", "B")]          # B chosen 2026-11-27 (user: in E the front block hides most of the view)
SPEC, FR, CAM_A, CAM_C = SC["spec"], (SC["fr"], None), SC["cam_a"], SC["cam_c"]
TAG = SPEC.replace(":", "_")


def project(p, cam, W, H, fovy):
    """world points (n, 3) -> pixel (n, 2) for a MuJoCo free camera"""
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); up = np.array([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
    r = np.cross(f, up); pos = np.asarray(cam.lookat) - cam.distance * f; d = np.asarray(p) - pos
    x, y, z = d @ r, d @ up, d @ f; fl = (H / 2) / np.tan(np.radians(fovy) / 2)
    return np.c_[W / 2 + fl * x / z, H / 2 - fl * y / z]


def states(scratch):
    f = OUT / f"fig1_states_{TAG}.npz"
    if f.exists():
        return dict(np.load(f))
    pol = pickle.loads((Path(scratch) / f"hl/{SC['src']}_policy.pkl").read_bytes())[SPEC]["qpos"]
    flt = pickle.loads((Path(scratch) / f"hl/{SC['src']}_chunk.pkl").read_bytes())[SPEC]["qpos"]
    out = {"pol": pol, "flt": flt}; np.savez(f, **out); return out


def hull(p):
    """2-D convex hull (monotone chain), counter-clockwise"""
    p = sorted(map(tuple, np.round(p, 6)))

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def renders(S):
    """(a) frames; (b) the decision state, the 16 copies' end states, and the side-view geometry of the edit"""
    import mujoco
    import paper_render as PR
    import paper_tasks as T
    import pnp_task as P
    config, seed = SPEC.split(":"); sim = P.PnpSim(config); m = sim.model; d = mujoco.MjData(m); ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    A = 520; R = PR.Clean(m, A, A); camA = T.tile_cam(config, int(seed), *CAM_A, 0.0); out = {"a": {}, "path": {}}
    for k in ("pol", "flt"):
        xs = []
        for i in range(len(S[k])):                       # the held block's centre after every command, projected into (a)'s camera
            d.qpos[:] = S[k][i]; mujoco.mj_forward(m, d); xs.append(d.xpos[ob].copy())
        out["path"][k] = project(np.array(xs), camA, A, A, m.vis.global_.fovy)
        for f in FR:
            i = len(S[k]) - 1 if f is None else f; d.qpos[:] = S[k][i]; mujoco.mj_forward(m, d); out["a"][(k, f)] = R(d, camA)
    R.close()
    Z = np.load(OUT / f"copies_{TAG}.npz"); C = 300; R = PR.Clean(m, C, C); camC = T.tile_cam(config, int(seed), *CAM_C, 0.0)
    th = lambda q: (d.qpos.__setitem__(slice(None), q), mujoco.mj_forward(m, d), R(d, camC))[2]
    out["now"] = th(Z["now"]); out["pol"] = [th(q) for q in Z["pol_q"]]; out["edit"] = [th(q) for q in Z["edit_q"]]
    out["pol_bad"], out["edit_bad"] = Z["pol_bad"], Z["edit_bad"]; R.close()
    # side view (x, z) in mm relative to the held block; the commands are hand-position targets, so the block's displacement under a
    # command pair = the second target - the hand position now
    d.qpos[:] = Z["now"]; mujoco.mj_forward(m, d); hand = d.site_xpos[0].copy(); o = d.xpos[ob].copy()

    def side(body):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body); polys = []
        for g in (g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX):
            c, Rg, h = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            pts = np.array([c + Rg @ (h * (2 * np.array(ix) - 1)) for ix in np.ndindex(2, 2, 2)])
            polys.append(hull((pts[:, [0, 2]] - o[[0, 2]]) * 1000))
        return polys
    out["side"] = {"obj": side("obj"), "nb": side("n0"), "table": (P.TABLE_Z - o[2]) * 1000,
                   "pol": (Z["a"][1, [0, 2]] - hand[[0, 2]]) * 1000, "edit": (Z["out"][1, [0, 2]] - hand[[0, 2]]) * 1000}
    out["move_mm"] = {k: [round(float(v) * 1000, 1) for v in Z[k][1, :3] - hand] for k in ("a", "out")}; sim.close()
    out["tries"] = (Z["tries_off"][:, 1][:, [0, 2]] * 1000, Z["tries_k"])        # each candidate the trust region judged: (x, z) offset of the 2nd command, copies failing
    return out


def crop(im, top=0.10, bot=0.82, left=0.06, right=0.94):
    h, w = im.shape[:2]
    return im[int(h * top):int(h * bot), int(w * left):int(w * right)]


def img_ax(fig, rect, im, ec=GRID, lw=0.6):
    a = fig.add_axes(rect); a.imshow(im, interpolation="lanczos"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_edgecolor(ec); s.set_linewidth(lw)
    return a


def arrow(fig, a, b, color=INK2, lw=0.9, text=None, toff=(0, 0.015), fs=5.8, tc=None, ha="center"):
    from matplotlib.patches import FancyArrowPatch
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, shrinkA=0, shrinkB=0))
    if text:
        fig.text((a[0] + b[0]) / 2 + toff[0], (a[1] + b[1]) / 2 + toff[1], text, ha=ha, va="bottom", fontsize=fs, color=tc or color)


def grid8(fig, x, y, w, h, ims, bad, title, color):
    """2 x 4 thumbnails, red frame = this copy shows a new failure, green = none"""
    gw, gh = w / 4, h / 2
    for k, im in enumerate(ims):
        r, c = divmod(k, 4)
        img_ax(fig, [x + c * gw + 0.002, y + (1 - r) * gh + 0.004, gw - 0.004, gh - 0.008], crop(im, 0.10, 0.84, 0.10, 0.94), ec=RED if bad[k] else GREEN, lw=1.1)
    fig.text(x + w / 2, y + h + 0.018, title, ha="center", va="bottom", fontsize=6.6, color=color, fontweight="bold")


def critic_icon(fig, rect):
    """a small network: layers -> Q"""
    from matplotlib.patches import Polygon
    ax = fig.add_axes(rect); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x0, h0, h1 in ((0.22, 0.9, 0.62), (0.47, 0.62, 0.62), (0.68, 0.62, 0.3)):
        ax.add_patch(Polygon([[x0, 0.5 - h0 / 2], [x0 + 0.17, 0.5 - h1 / 2], [x0 + 0.17, 0.5 + h1 / 2], [x0, 0.5 + h0 / 2]], closed=True, fc="#e6effb", ec=BLUE, lw=0.8))
    ax.text(0.95, 0.5, "$Q$", ha="center", va="center", fontsize=6.4, color=INK)
    return ax


def edit_panel(fig, rect, G):
    """the edit to scale (side view): the held block now (solid), after the policy's move (dashed red) and after the edit (dashed green)"""
    from matplotlib.patches import Polygon
    a_ = fig.add_axes(rect); a_.set_aspect("equal"); a_.axis("off")
    a_.plot([-30, 62], [G["table"]] * 2, color=INK2, lw=0.9)
    for q in G["nb"]:
        a_.add_patch(Polygon(q, closed=True, fc="#b9895a", ec=INK, lw=0.6))
    for q in G["obj"]:
        a_.add_patch(Polygon(q, closed=True, fc=RED, ec=INK, lw=0.6, alpha=0.9))
        for k, col in (("pol", RED), ("edit", GREEN)):
            a_.add_patch(Polygon(q + G[k], closed=True, fc="none", ec=col, lw=1.0, ls=(0, (2.2, 1.4))))
    from matplotlib.lines import Line2D
    a_.legend(handles=[Line2D([], [], color=RED, lw=1.1, ls=(0, (2.2, 1.4)), label="after $a_\\pi$"),
                       Line2D([], [], color=GREEN, lw=1.1, ls=(0, (2.2, 1.4)), label="after edit")],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=5.6, handlelength=1.6, columnspacing=0.8, handletextpad=0.4)
    a_.set_xlim(-24, 52); a_.set_ylim(G["table"] - 2, 46)
    return a_


def tr_panel(fig, rect, tries, D):
    """the trust-region search in the side view: offsets of the move from a_pi (mm). Each step tests two candidates (straight and Adam) at
    radius D around the current move; accepted when fewer copies fail (green path), otherwise D shrinks or grows (grey crosses)"""
    from matplotlib.patches import Circle
    P_, K = tries; a_ = fig.add_axes(rect); a_.set_aspect("equal"); a_.axis("off")
    acc = [0]                                            # accepted iterates: each candidate pair, keep the better if it beats the current
    for i in range(1, len(K), 2):
        j = i if K[i] <= K[min(i + 1, len(K) - 1)] else i + 1
        if K[j] < K[acc[-1]]:
            acc.append(j)
    for i in range(1, len(K)):
        if i not in acc:
            a_.plot(*P_[i], "x", ms=3.0, mew=0.8, color="#b5b4af", zorder=3)
    for i0, i1 in zip(acc[:-1], acc[1:]):
        a_.add_patch(Circle(P_[i0], D, fc=(0.106, 0.686, 0.478, 0.07), ec=(0.106, 0.686, 0.478, 0.8), lw=0.6, ls=(0, (2, 1.5))))
        a_.annotate("", xy=P_[i1], xytext=P_[i0], arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.1, mutation_scale=6, shrinkA=1.5, shrinkB=1.5), zorder=5)
    a_.plot(*P_[0], "o", ms=4, color=RED, zorder=6); a_.text(P_[0][0], P_[0][1] - D - 0.8, f"$a_\\pi$: {K[0]}", fontsize=6.0, color=RED, ha="center", va="top", fontweight="bold")
    for n, i in enumerate(acc[1:]):
        last = n == len(acc) - 2
        a_.plot(*P_[i], "s" if last else "o", ms=4 if last else 3.2, color=GREEN, mec=INK if last else GREEN, mew=0.6, zorder=6)
        a_.text(P_[i][0] + (0 if last else 1.8), P_[i][1] + (2.2 if last else 0.6), f"{K[i]}", fontsize=6.0, color=GREEN, ha="center" if last else "left", va="bottom", fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.2, alpha=0.7))
    a_.set_xlim(-28, 10); a_.set_ylim(-D - 6, 19)
    return a_


def main(scratch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    S = states(scratch); Rr = renders(S); info = json.loads((OUT / f"copies_{TAG}.json").read_text())
    fig = plt.figure(figsize=(7.16, 2.62))
    # (a) one episode, two runs
    x0, w, h, gap = 0.004, 0.124, 0.40, 0.006; ys = (0.475, 0.035)
    for r, k in enumerate(("pol", "flt")):
        for c, f in enumerate(FR):
            im = Rr["a"][(k, f)]; a = img_ax(fig, [x0 + c * (w + gap), ys[r], w, h], crop(im, 0.12, 0.84, 0.10, 0.90))
            if f is None:                               # the held block's path from lowering to the end: this run solid, the other dashed
                H_, W_ = im.shape[:2]
                for kk, col in (("pol", RED), ("flt", GREEN)):
                    p_ = Rr["path"][kk][SC["p0"]:SC["p1"]] - [W_ * 0.10, H_ * 0.12]
                    a.plot(p_[:, 0], p_[:, 1], color=col, lw=1.3 if kk == k else 1.0, ls="-" if kk == k else (0, (2.2, 1.4)), alpha=0.95, zorder=4)
                    a.plot(*p_[-1], "o", ms=2.6, color=col, zorder=5)
                a.set_xlim(-0.5, W_ * 0.80 - 0.5); a.set_ylim(H_ * 0.72 - 0.5, -0.5)
            a.text(0.03, 0.97, f"{f / 10:.1f} s" if f else "end", transform=a.transAxes, va="top", fontsize=5.8, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
            if f is None:
                ok = k == "flt"; a.text(0.97, 0.04, "success" if ok else "neighbour toppled", transform=a.transAxes, ha="right", fontsize=5.6,
                                       color="white", bbox=dict(fc=GREEN if ok else RED, ec="none", pad=0.8))
        fig.text(x0 + w + gap / 2, ys[r] + h + 0.008, ("policy alone", "policy + filter")[r], ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=RED if r == 0 else GREEN)
    fig.text(x0, 0.965, "(a) One episode, two runs", fontsize=7.4, fontweight="bold", color=INK)
    # (b) the filter at one decision: two lanes, orthogonal arrows, short labels (details in the caption)
    bx = 0.278; fig.text(bx - 0.004, 0.965, "(b) The filter at one decision (every 0.2 s)", fontsize=7.4, fontweight="bold", color=INK)

    def lane(y0, y1, fc, label, col):
        fig.patches.append(FancyBboxPatch((bx - 0.004, y0), 0.998 - bx, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure, fc=fc, ec="none", zorder=-5))
        fig.text(bx + 0.004, y1 - 0.02, label, ha="left", va="top", fontsize=6.8, fontweight="bold", color=col)

    def box(x, y, w_, h_, text, ec, fs=6.6, fc="white"):
        fig.patches.append(FancyBboxPatch((x, y), w_, h_, boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure, fc=fc, ec=ec, lw=0.9))
        fig.text(x + w_ / 2, y + h_ / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold")

    def path(pts, color, lw=1.0):                       # orthogonal polyline ending in an arrow head
        for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
            fig.lines.append(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure, color=color, lw=lw, solid_capstyle="butt"))
        arrow(fig, pts[-2], pts[-1], color=color, lw=lw)
    lane(0.52, 0.915, "#f3f7fd", "1  When to imagine", BLUE); lane(0.02, 0.50, "#f2f9f5", "2  What is safe", GREEN)
    c1 = 0.685
    img_ax(fig, [bx + 0.006, c1 - 0.13, 0.08, 0.26], crop(Rr["now"], 0.04, 0.80, 0.08, 0.92))
    fig.text(bx + 0.010, c1 + 0.122, "now", ha="left", va="top", fontsize=5.8, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    cx0 = bx + 0.118; critic_icon(fig, [cx0, c1 - 0.075, 0.075, 0.15])
    arrow(fig, (bx + 0.089, c1), (cx0 + 0.014, c1), text="$s, a_\\pi$", toff=(0, 0.012), tc=INK)
    fig.text(cx0 + 0.040, c1 + 0.09, "critic", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=BLUE)
    gx0, gw_, gh_ = 0.505, 0.165, 0.15
    box(gx0, c1 - gh_ / 2, gw_, gh_, "$Q(s,a_\\pi) > 0.9\\,V(s)$ ?", BLUE, fs=7.0)
    arrow(fig, (cx0 + 0.080, c1), (gx0 - 0.003, c1))
    g1w, g2w, gh, by = 0.19, 0.19, 0.30, 0.05; g1x = bx + 0.012; g2x = 0.992 - g2w; ew = 0.235; ex = (g1x + g1w + g2x) / 2 - ew / 2
    rbw = 0.085; rbx = g2x + g2w / 2 - rbw / 2
    box(rbx, c1 - 0.05, rbw, 0.10, "robot", INK2, fs=7.4, fc="#f1f0ed")
    arrow(fig, (gx0 + gw_ + 0.003, c1), (rbx - 0.003, c1), text="yes", toff=(0, 0.012), tc=INK2, fs=6.4)
    gcx = gx0 + gw_ / 2; top2 = by + gh + 0.06
    path([(gcx, c1 - gh_ / 2 - 0.002), (gcx, 0.44), (g1x + g1w / 2, 0.44), (g1x + g1w / 2, top2 + 0.002)], RED)
    fig.text(gcx + 0.006, 0.49, "no: imagine", ha="left", va="bottom", fontsize=6.4, color=RED, fontweight="bold")
    grid8(fig, g1x, by, g1w, gh, Rr["pol"], Rr["pol_bad"], f"$a_\\pi$: {info['k_policy']} of 8 copies fail", RED)
    edit_panel(fig, [ex, by + 0.04, ew * 0.46, gh - 0.02], Rr["side"])
    tr_panel(fig, [ex + ew * 0.47, by + 0.03, ew * 0.53, gh - 0.01], Rr["tries"], info["tr_dbest"])
    fig.text(ex + ew / 2, by + gh + 0.018, "edit the move in a trust region", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
    arrow(fig, (g1x + g1w + 0.004, by + gh / 2), (ex - 0.004, by + gh / 2))
    grid8(fig, g2x, by, g2w, gh, Rr["edit"], Rr["edit_bad"], f"edit: {info['k_edit']} of 8 copies fail", GREEN)
    arrow(fig, (ex + ew + 0.004, by + gh / 2), (g2x - 0.004, by + gh / 2))
    arrow(fig, (g2x + g2w / 2, top2), (g2x + g2w / 2, c1 - 0.053), color=GREEN, lw=1.0)
    fig.text(g2x + g2w / 2 + 0.006, 0.49, "send the edit", ha="left", va="bottom", fontsize=6.4, color=GREEN, fontweight="bold")
    print("moves (mm, block displacement over 2 commands):", Rr["move_mm"])
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1.{ext}", dpi=400)
    print("wrote", OUT / "fig1.pdf")


if __name__ == "__main__":
    main(sys.argv[1])
