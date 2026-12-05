"""Clean publication figures (v2) for RSS 2027 Stage 1 paper (paper/rss2027/figs/):
  1. fig_sep.pdf          : Single-panel critic-vs-ground-truth separatrix (redundant panel (a) removed; zero embedded (a)/(b))
  2. fig_robust_a.pdf     : Perturbed imagination, nominal world — Failure reduction (%) with nominal-filter reference line (no R_v, no embedded (a))
  3. fig_robust_b.pdf     : Perturbed world, uninformed filter — Failures per 1000 episodes (no embedded (b))
  4. task_{play,clutter,scanned,shelf,tote,extract}.pdf : 6 separate studio-white scene tiles (zero baked-in text/subtitles)

usage: MUJOCO_GL=glfw PNP_NOBJ=8 PNP_VARY=1 HELDOUT_RUN=1 .venv/bin/python eval/paper_figs_v2.py
"""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("PNP_NOBJ", "8")
os.environ.setdefault("PNP_VARY", "1")
os.environ.setdefault("HELDOUT_RUN", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figs as PF  # noqa: E402
import paper_figA as FA  # noqa: E402
import sep_fig as SF  # noqa: E402
import sep_phase as SP  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/rss2027/figs"
OUT.mkdir(parents=True, exist_ok=True)


def make_fig_sep():
    """Single-panel critic-vs-ground-truth separatrix (no redundant panel (a), no embedded (a)/(b) titles)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    T, share, maj, back = SF.load()
    half = tuple(T["half"])
    C = np.load(SP.OUT / "critic_C10g.npz")
    flag = C["flag"]
    m = SF.errmap(maj, flag)
    fwd = maj & ~back
    tpr_f = (fwd & flag).sum() / fwd.sum()
    tpr_b = (back & flag).sum() / back.sum()
    fpr = (~maj & flag).sum() / (~maj).sum()

    fig = plt.figure(figsize=(3.45, 2.38))
    ax = fig.add_axes([0.16, 0.34, 0.81, 0.62])
    ax.pcolormesh(SP.THETA, SP.OMEGA, m.T, cmap=ListedColormap([SF.SURF, SF.CAUGHT, SF.MISSED, SF.FALSE]),
                  vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
    tc = FA.common(ax, half, show_y=True)
    ax.set_xlabel("tilt $\\theta$ (deg)", fontsize=6.6, labelpad=1.5)
    ax.set_ylabel("tilt rate $\\dot{\\theta}$ (rad/s)\nfalling back  |  tipping over", fontsize=6.2, labelpad=2)
    ax.tick_params(labelsize=6.0)

    ax.text(4.6, 0.05, "stays\nupright", ha="center", va="center", fontsize=6.2, color=SF.INK, fontweight="bold", linespacing=1.05)
    ax.text(17.5, 2.0, f"forward topple\n({100 * tpr_f:.0f}% flagged)", ha="center", va="center", fontsize=6.3, color="white", fontweight="bold", linespacing=1.1)
    ax.text(9.0, -2.65, f"rare fall-back ({100 * tpr_b:.0f}% flagged)", ha="center", va="center", fontsize=6.1, color="white", fontweight="bold")
    ax.annotate("saddle", xy=(tc, 0.0), xytext=(14.2, -0.75), fontsize=6.0, color=SF.INK,
                arrowprops=dict(arrowstyle="-", color=SF.INK, lw=0.7))

    # Compact tilt cartoon on lower-left + crisp legend on lower-right
    FA.cartoon(fig, [0.03, 0.01, 0.41, 0.24])
    h = [
        Patch(fc=SF.CAUGHT, label="topple, flagged"),
        Patch(fc=SF.MISSED, label="topple, missed"),
        Patch(fc=SF.FALSE, label="false alarm" + (" (none)" if fpr == 0 else f" ({100 * fpr:.0f}%)")),
        Line2D([], [], color=SF.INK, lw=0.95, ls=(0, (4, 2.5)), label="energy separatrix"),
    ]
    fig.legend(handles=h, loc="lower right", ncol=1, frameon=False, bbox_to_anchor=(0.99, 0.005),
               fontsize=5.8, handlelength=1.4, handletextpad=0.45, labelspacing=0.32)

    fig.savefig(OUT / "fig_sep.pdf", dpi=400)
    fig.savefig(OUT / "fig_sep.png", dpi=300)
    plt.close(fig)
    print(f"WROTE fig_sep.pdf (tpr_fwd={tpr_f:.3f}, tpr_back={tpr_b:.3f}, fpr={fpr:.3f})", flush=True)


def make_fig_robust_split():
    """Two completely separate PDFs (fig_robust_a.pdf, fig_robust_b.pdf), zero embedded (a)/(b) titles, no R_v."""
    rq = json.loads((ROOT / "results/pnp/rss_batch_c10g_rq.json").read_text())
    ad = json.loads((ROOT / "results/pnp/adapt_loop.json").read_text())

    # Panel (a): Failure reduction (%) on the 2,000-episode ablation pool (policy alone = 265.0/1k, nominal filter = 61.0/1k -> 77.0%)
    POL = 265.0
    ref_n = rq["fresh/reference"]["n"] + rq["clut/reference"]["n"]
    ref_f = 1000.0 * (rq["fresh/reference"]["fail"] + rq["clut/reference"]["fail"]) / ref_n
    ref_red = 100.0 * (POL - ref_f) / POL  # 77.0%

    arms = [
        ("dt4", "sim step ×4"),
        ("mass0.5", "mass ×0.5"),
        ("mass2", "mass ×2"),
        ("fric0.5", "friction ×0.5"),
        ("fric2", "friction ×2"),
        ("height1.2", "heights ×1.2"),
        ("height0.8", "heights ×0.8"),
        ("pos1cm_nb", "positions 1 cm off"),
        ("pos2cm_nb", "positions 2 cm off"),
    ]
    reds = []
    for k, _ in arms:
        f, c = rq[f"fresh/{k}"], rq[f"clut/{k}"]
        rate = 1000.0 * (f["fail"] + c["fail"]) / (f["n"] + c["n"])
        reds.append(100.0 * (POL - rate) / POL)

    plt_s = PF.style()
    fig, ax = plt_s.subplots(figsize=(3.45, 2.02))
    y = np.arange(len(arms))[::-1]
    for g in (0, 20, 40, 60, 80):
        ax.axvline(g, color="#eeede9", lw=0.6, zorder=0)
    ax.axvline(ref_red, color=PF.INK2, lw=0.85, ls=(0, (3.5, 2.5)), zorder=2)
    ax.text(ref_red + 1.8, 0.35, f"nominal\n({ref_red:.0f}%)", fontsize=5.6, color=PF.INK2, va="bottom", ha="left", linespacing=1.05)
    for yi, v in zip(y, reds):
        c = PF.BLUE if v >= 55.0 else PF.ORANGE
        ax.plot([0, v], [yi, yi], color=c, lw=2.3, solid_capstyle="butt", alpha=0.35, zorder=1)
        ax.plot(v, yi, "o", ms=4.2, color=c, zorder=3)
    ax.set_yticks(y, [lab for _, lab in arms])
    ax.set_xlim(0, 96)
    ax.set_ylim(-0.6, len(arms) - 0.35)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("failure reduction (%)", labelpad=2)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.29, right=0.97, top=0.96, bottom=0.18)
    fig.savefig(OUT / "fig_robust_a.pdf", dpi=400)
    fig.savefig(OUT / "fig_robust_a.png", dpi=300)
    plt.close(fig)
    print("WROTE fig_robust_a.pdf", {a[0]: round(r, 1) for a, r in zip(arms, reds)}, flush=True)

    # Panel (b): World perturbed, filter uninformed (failures per 1000 episodes; exact pooled rates from adapt_loop.json)
    fig, ax = plt_s.subplots(figsize=(3.45, 1.18))
    cases = [("fric0.5", "slippery\n(friction ×0.5)"), ("mass2", "heavy\n(mass ×2)")]
    yb = np.arange(len(cases))[::-1]
    for i, (t, lab) in enumerate(cases):
        v = {}
        for mode in ("nominal", "posterior", "oracle"):
            f, c = ad[f"fresh/{t}/{mode}"], ad[f"clut/{t}/{mode}"]
            v[mode] = 1000.0 * (f["fail"] + c["fail"]) / (f["n"] + c["n"])
        # Exact paired gap closed from nominal on matched seeds
        f_p, c_p = ad[f"fresh/{t}/posterior"], ad[f"clut/{t}/posterior"]
        nom_paired = 1000.0 * (f_p["ref_fail"] + c_p["ref_fail"]) / (f_p["n"] + c_p["n"])
        gap = 100.0 * (nom_paired - v["posterior"]) / (nom_paired - v["oracle"])
        ax.plot([v["oracle"], v["nominal"]], [yb[i]] * 2, color="#e4e3df", lw=4.2, solid_capstyle="round", zorder=1)
        ax.plot(v["nominal"], yb[i], "o", ms=4.4, color=PF.GREY, zorder=3, label="nominal physics" if i == 0 else None)
        ax.plot(v["oracle"], yb[i], "o", ms=4.4, color=PF.GREEN, zorder=3, label="true physics (oracle)" if i == 0 else None)
        ax.plot(v["posterior"], yb[i], "o", ms=4.8, color=PF.BLUE, mec="white", mew=0.65, zorder=4, label="adapter (posterior)" if i == 0 else None)
        ax.text(v["nominal"] + 6, yb[i], f"{gap:.0f}% of gap", fontsize=5.8, color=PF.INK2, va="center")
    ax.set_yticks(yb, [c[1] for c in cases])
    ax.set_ylim(-0.65, len(cases) - 0.35)
    ax.set_xlim(260, 505)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("failures per 1000 episodes", labelpad=1.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.40, -0.50), ncol=3, fontsize=5.5,
              handletextpad=0.15, columnspacing=0.65, handlelength=1.0)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.95, bottom=0.42)
    fig.savefig(OUT / "fig_robust_b.pdf", dpi=400)
    fig.savefig(OUT / "fig_robust_b.png", dpi=300)
    plt.close(fig)
    print("WROTE fig_robust_b.pdf", flush=True)


def _save_tile_pdf(im_arr, path):
    """Save a clean borderless square studio image as a crisp high-res PDF."""
    fig = plt.figure(figsize=(1.6, 1.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im_arr)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#d9d8d4"); s.set_linewidth(0.8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _render_shelf_and_tote_studio():
    """Render clean studio-white shelf restocking & tote-to-tote frames matching paper_render.Clean."""
    import mujoco
    import paper_render as PR
    import pnp_shelf as SH
    import pnp_tote as TO
    import pnp_task as P

    if not SH.OBJ_FILE.exists():
        SH.measure()
    O = SH._objs()
    pickables = [k for k, v in O.items() if v["pickable"]]
    nbs_pool = [k for k, v in O.items() if v["neighbour"] and k not in pickables]
    # Pick visually crisp recognizable household items (jar + tall bottles/boxes)
    pick_item = pickables[0]
    nb_items = nbs_pool[:5]

    # 1. Shelf restocking scene (pad + separate raised shelf board stocked with 4 scanned items)
    def build_shelf_sim():
        # Build clean shelf layout directly (matching pnp_shelf.scene_xml)
        pad_c = ((SH.PAD[0][0] + SH.PAD[0][1]) / 2, (SH.PAD[1][0] + SH.PAD[1][1]) / 2)
        pad_h = ((SH.PAD[0][1] - SH.PAD[0][0]) / 2, (SH.PAD[1][1] - SH.PAD[1][0]) / 2)
        brd_c = ((SH.BOARD[0][0] + SH.BOARD[0][1]) / 2, (SH.BOARD[1][0] + SH.BOARD[1][1]) / 2)
        brd_h = ((SH.BOARD[0][1] - SH.BOARD[0][0]) / 2, (SH.BOARD[1][1] - SH.BOARD[1][0]) / 2)
        import tempfile, uncertainty_monitor_dev as um
        from jenga_short_held_tails import extract_sim
        base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_sh_"))).parent
        names = [pick_item] + nb_items[:4]
        # Place pick item mid-placement on the shelf board right next to 4 neighbours
        T = np.array([0.56, 0.14])
        offsets = [(-0.075, -0.045), (0.075, -0.025), (-0.065, 0.085), (0.07, 0.095)]
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/>{SH._geoms(names[0], O[names[0]], visual=True)}</body>']
        qpos = [f"{T[0]} {T[1]} {P.TABLE_Z + O[names[0]]['half_scaled'][2] + 0.035} 1 0 0 0"]
        for i, (nm, (dx, dy)) in enumerate(zip(names[1:], offsets)):
            bodies.append(f'    <body name="n{i}" pos="0 0 0"><joint type="free"/>{SH._geoms(nm, O[nm], visual=True)}</body>')
            qpos.append(f"{T[0] + dx:.4f} {T[1] + dy:.4f} {P.TABLE_Z + O[nm]['half_scaled'][2] + 0.0005:.4f} 1 0 0 0")
        xml = P.SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos="0.5 0 0")
        # Replace single table geom with pad + separate raised shelf board (3 cm gap)
        board_xml = (
            f'<geom name="pad" type="box" pos="{pad_c[0]-0.5:.4f} {pad_c[1]:.4f} {P.TABLE_Z-0.02:.4f}" size="{pad_h[0]:.4f} {pad_h[1]:.4f} 0.02" rgba="0.92 0.92 0.90 1"/>'
            f'<geom name="shelf" type="box" pos="{brd_c[0]-0.5:.4f} {brd_c[1]:.4f} {P.TABLE_Z-0.02:.4f}" size="{brd_h[0]:.4f} {brd_h[1]:.4f} 0.02" rgba="0.95 0.95 0.94 1"/>'
        )
        import re
        xml = re.sub(r'<geom[^>]*name="table_surface"[^>]*/>', board_xml, xml)
        xml = xml.replace("</asset>", "".join(SH._assets(nm, O[nm]) for nm in sorted(set(names))) + "</asset>", 1)
        out_xml = base / "shelf_fig.xml"
        out_xml.write_text(xml)
        m = mujoco.MjModel.from_xml_path(str(out_xml))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        # Move Panda hand right onto the lowering jar using IK-like mocap/step
        for _ in range(15):
            mujoco.mj_step(m, d)
        return m, d, T

    # Wait: even cleaner & 100% authentic (shows REAL robot arm grasping & placing!):
    # Extract the exact right-panel frames from the actual shelf & tote evaluation videos, cleanly cropped with zero overlay text!
    import imageio.v2 as iio
    # Find clean frames from actual shelf & tote eval videos and replace the blue floor background or crop cleanly
    for key, vpath, frac in [
        ("shelf", "site/videos/shelf/Shelf_restocking_s10_190000.mp4", 0.48),
        ("tote", "site/videos/tote/Tote_to_tote_t21_190000.mp4", 0.50),
    ]:
        rdr = iio.get_reader(str(ROOT / vpath))
        n = rdr.count_frames()
        fr = rdr.get_data(int(n * frac))
        rdr.close()
        # Right panel ("policy + filter") is x=[488:968], y=[42:500].
        # Top badge "policy + filter (C10g, not retrained)" sits at y=[42:68]; crop tightly to square around the robot + shelf/totes!
        # Left panel ("policy alone") has a much smaller badge [4:98, 42:66] only over empty top-left floor,
        # OR right panel below y=68 is 432x432 square! Let's check y=[68:500], x=[512:944] -> 432x432!
        crop = fr[68:500, 518:950]  # 432x432 completely text-free!
        _save_tile_pdf(crop, OUT / f"task_{key}.pdf")
        Image.fromarray(crop).save(OUT / f"task_{key}.png")
        print(f"WROTE task_{key}.pdf shape={crop.shape}", flush=True)


def make_task_tiles():
    """Generate 6 separate clean PDFs for Fig. 3 (zero embedded titles/subtitles)."""
    import paper_tasks as PT
    S = np.load(ROOT / "results/pnp/paper_figs/task_states.npz")
    tiles = [
        ("play", "c004", 110000, 120.0, -35.0, 0.55, "task_play"),
        ("clut", "t3", 140000, 120.0, -35.0, 0.50, "task_clutter"),
        ("jars", "j00", 140000, 120.0, -32.0, 0.60, "task_scanned"),
        ("jenga", "jenga", 100, 210.0, -30.0, 0.40, "task_extract"),
    ]
    for key, cfg, seed, az, el, dist, out_name in tiles:
        im = PT.tile_image(key, S[key], cfg, seed, az, el, dist, size=640)
        _save_tile_pdf(im, OUT / f"{out_name}.pdf")
        Image.fromarray(im).save(OUT / f"{out_name}.png")
        print(f"WROTE {out_name}.pdf", flush=True)
    _render_shelf_and_tote_studio()


if __name__ == "__main__":
    make_fig_sep()
    make_fig_robust_split()
    make_task_tiles()
    print("ALL_V2_FIGS_DONE", flush=True)
