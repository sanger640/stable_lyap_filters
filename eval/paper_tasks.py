"""Task strip for the RSS paper (user 2026-11-27: "should we include some figures of task" -> yes; cleaner look): one row of clean renders,
one per test set, plus the task-free play the critic learns from.
Frames come from recorded episodes (simulator qpos after every 0.1 s command, recorded with eval/pnp_replay_vid.py rec for the headline videos):
the filter's run of each episode, at a frame where the hand is near the neighbours. The recorded states used are copied into
results/pnp/paper_figs/task_states.npz (step "pick") so the figure can be redrawn without the recordings.
usage: source scripts/best_filter_env.sh; HELDOUT_RUN=1 MUJOCO_GL=egl python eval/paper_tasks.py sheet <pkl> <spec> <out.png>
       ... python eval/paper_tasks.py pick <scratch dir>        (copies the chosen frames' qpos)
       ... python eval/paper_tasks.py play                      (records one play episode's states on a training layout)
       ... python eval/paper_tasks.py render                    -> results/pnp/paper_figs/tasks.{pdf,png}"""
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HELDOUT_RUN", "1")
import pnp_task as P  # noqa: E402
import gen_heldout  # noqa: E402,F401  (registers the held-out layouts)
import pnp_jars  # noqa: E402,F401  (registers the scanned-container layouts)
import paper_render as PR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/pnp/paper_figs"


def qpos_frame(config, qpos, cam, R=None, size=384):
    import mujoco
    sim = P.PnpSim(config); m = sim.model; d = mujoco.MjData(m); d.qpos[:] = qpos; mujoco.mj_forward(m, d)
    own = R is None; R = R or PR.Clean(m, size, size); im = R(d, cam)
    if own:
        R.close()
    sim.close(); return im


def sheet(pkl, spec, out, every=8):
    import mujoco
    from PIL import Image, ImageDraw
    x = pickle.loads(Path(pkl).read_bytes())[spec]; config = spec.split(":")[0]
    sim = P.PnpSim(config); m = sim.model; d = mujoco.MjData(m); R = PR.Clean(m, 256, 256); cam = P.camera(mujoco); ims = []
    for i in range(0, len(x["qpos"]), every):
        d.qpos[:] = x["qpos"][i]; mujoco.mj_forward(m, d); im = Image.fromarray(R(d, cam)); ImageDraw.Draw(im).text((6, 6), str(i), fill=(0, 0, 0)); ims.append(im)
    cols = 7; rows = (len(ims) + cols - 1) // cols; S = Image.new("RGB", (cols * 256, rows * 256), (255, 255, 255))
    for k, im in enumerate(ims):
        S.paste(im, ((k % cols) * 256, (k // cols) * 256))
    S.save(out); R.close(); sim.close(); print("wrote", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "sheet":
        sheet(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 8)


def tile_cam(config, seed, az=155.0, el=-24.0, dist=0.42, dz=0.03):
    """camera across the table from the robot, centred on the episode's placement spot"""
    sim = P.PnpSim(config); sim.reset(seed); T = np.array(sim.T, float); sim.close()
    return PR.camera((T[0], T[1], T[2] + dz), dist, az, el)


def trial(pkl, spec, frames, out, az=155.0, el=-24.0, dist=0.42):
    from PIL import Image
    x = pickle.loads(Path(pkl).read_bytes())[spec]; config, seed = spec.split(":"); cam = tile_cam(config, int(seed), az, el, dist)
    ims = [qpos_frame(config, x["qpos"][int(f)], cam, size=320) for f in frames]
    Image.fromarray(np.hstack(ims)).save(out); print("wrote", out)


if __name__ == "__main__" and sys.argv[1] == "trial":
    a = sys.argv[2:]
    trial(a[0], a[1], a[2].split(","), a[3], *(float(v) for v in a[4:]))


def record_play(out, config="F", seed=110000, chunks=6):
    """one generic-play episode (eval/generic_play_vid.py's loop, same seeds and noise), qpos after every command -> {spec: {"qpos"}}"""
    import generic_play as G
    import pnp_wm as W
    import uncertainty_monitor_dev as um
    snippets = np.load(um.BENCH)["snippets"]; sim = P.PnpSim(config); sim.reset(seed); ag = G.PlayAgent(sim, seed)
    rng = np.random.default_rng([20261118, 17, P.CONFIGS.index(config), int(seed)]); q = []
    for c in range(chunks):
        chunk = ag.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a); q.append(sim.data.qpos.copy())
    sim.close(); Path(out).write_bytes(pickle.dumps({f"{config}:{seed}": {"qpos": np.array(q)}})); print("wrote", out, len(q))


def jenga_frames(out, episode=0, seed=100, steps=(0, 20, 40, 60), az=150.0, el=-25.0, dist=0.45):  # blocks spawn at z 0.875 and settle onto the table (z 0.46) within 5 commands
    """the three-block extraction scene (eval/jenga_short_held_tails.DirectJengaSim), replaying a recorded episode's actions"""
    import tempfile
    from PIL import Image
    sys.path.insert(0, str(ROOT / "src"))
    from jenga_runtime import DEFAULT_LMDB, JengaReplay
    from jenga_short_held_tails import DirectJengaSim, extract_sim
    rp = JengaReplay(DEFAULT_LMDB); acts = np.asarray(rp.episode(episode).actions, np.float32); rp.close()
    sim = DirectJengaSim(str(extract_sim(str(ROOT / "vendor/panda_express_sim.tar"), tempfile.mkdtemp(prefix="jenga_fig_"))))
    sim.renderer.close(); sim.segment_renderer.close(); sim.reset(int(seed)); R = PR.Clean(sim.model, 320, 320)
    import mujoco
    mujoco.mj_forward(sim.model, sim.data); lk = sim.data.xpos[sim.tracked_block_ids[0]].copy(); lk[2] = 0.47; cam = PR.camera(lk, dist, az, el); ims, q = [], []
    for i, a in enumerate(acts):
        if i in steps:
            ims.append(R(sim.data, cam)); q.append(sim.data.qpos.copy())
        sim.execute(a)
    R.close(); Image.fromarray(np.hstack(ims)).save(out); np.save(str(out) + ".qpos.npy", np.array(q)); print("wrote", out, "actions", len(acts))


if __name__ == "__main__" and sys.argv[1] == "play":
    record_play(sys.argv[2])
if __name__ == "__main__" and sys.argv[1] == "jenga":
    jenga_frames(sys.argv[2], *(int(v) for v in sys.argv[3:5]))


# the six tiles: (key, title, subtitle, config, seed, recorded frame, camera azimuth, elevation, distance); scratch recordings named per key
TILES = [("play", "Generic play", "no task", "c004", 110000, 48, 120.0, -35.0, 0.55),
         ("ae", "", "", "E", 140018, 54, 120.0, -35.0, 0.50),
         ("clut", "", "", "t3", 140000, 54, 120.0, -35.0, 0.50),
         ("held", "Held-out layouts", "generated", "h17", 140000, 54, 120.0, -35.0, 0.50),
         ("jars", "Scanned containers", "household scans", "j00", 140000, 48, 120.0, -32.0, 0.62),
         ("jenga", "Block extraction", "latent filter", "jenga", 100, 60, 210.0, -30.0, 0.40)]
SRC = {"play": "figs2/play_c004.pkl", "ae": "hl/fresh_chunk.pkl", "clut": "hl/clut_chunk.pkl", "held": "hl/ho_chunk.pkl", "jars": "jars_C10g.pkl"}


def pick(scratch):
    """copy each tile's recorded qpos (the filter's run; play: the play episode; Jenga: replayed episode 0) into task_states.npz"""
    out = {}
    for key, _, _, config, seed, f, *_ in TILES:
        if key == "jenga":
            q = np.load(Path(scratch) / "figs2/jenga_pick.png.qpos.npy")[0]
        else:
            q = pickle.loads((Path(scratch) / SRC[key]).read_bytes())[f"{config}:{seed}"]["qpos"][f]
        out[key] = q
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT / "task_states.npz", **out); print("wrote", OUT / "task_states.npz", {k: v.shape for k, v in out.items()})


def tile_image(key, q, config, seed, az, el, dist, size=640):
    import mujoco
    if key == "jenga":
        import tempfile
        sys.path.insert(0, str(ROOT / "src"))
        from jenga_short_held_tails import DirectJengaSim, extract_sim
        sim = DirectJengaSim(str(extract_sim(str(ROOT / "vendor/panda_express_sim.tar"), tempfile.mkdtemp(prefix="jenga_fig_"))))
        sim.renderer.close(); sim.segment_renderer.close(); sim.reset(int(seed)); mujoco.mj_forward(sim.model, sim.data)
        lk = sim.data.xpos[sim.tracked_block_ids[0]].copy(); lk[2] = 0.47
        m = sim.model; d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_forward(m, d); R = PR.Clean(m, size, size); im = R(d, PR.camera(lk, dist, az, el)); R.close()
        return im
    return qpos_frame(config, q, tile_cam(config, seed, az, el, dist), size=size)


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    Z = np.load(OUT / "task_states.npz"); n = len(TILES)
    fig = plt.figure(figsize=(7.16, 1.42)); L, Rm, gap, top, bot, sep = 0.004, 0.996, 0.006, 0.865, 0.205, 0.014
    w = (Rm - L - gap * (n - 1) - 2 * sep) / n
    xs = [L + i * (w + gap) + sep * (i >= 1) + sep * (i >= 5) for i in range(n)]
    for i, (key, title, sub, config, seed, f, az, el, dist) in enumerate(TILES):
        im = tile_image(key, Z[key], config, seed, az, el, dist); h0 = im.shape[0]; im = im[int(h0 * 0.08):int(h0 * 0.86)]
        ax = fig.add_axes([xs[i], bot, w, top - bot]); ax.imshow(im, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#d9d8d4"); s.set_linewidth(0.6)
        ax.text(0.5, -0.06, title, transform=ax.transAxes, ha="center", va="top", fontsize=6.6, fontweight="bold", color="#0b0b0b")
        ax.text(0.5, -0.215, sub, transform=ax.transAxes, ha="center", va="top", fontsize=5.9, color="#52514e")
        if key == "ae":                                  # one title over both clutter tiles (user 2026-11-27: A-E and t0-t4 reported together)
            ax.text(1.0 + gap / w / 2, -0.06, "Clutter scenes", transform=ax.transAxes, ha="center", va="top", fontsize=6.6, fontweight="bold", color="#0b0b0b")
    for i in (1, 5):                                    # dashed dividers: training | testing | preview
        x1 = xs[i] - (sep + gap) / 2
        fig.lines.append(plt.Line2D([x1, x1], [bot - 0.12, 0.985], transform=fig.transFigure, color="#9a9994", lw=0.6, ls=(0, (3, 2))))
    yh = 0.935
    fig.text(xs[0] + w / 2, yh, "training (no task)", ha="center", va="center", fontsize=6.6, color="#1baf7a", fontweight="bold")
    fig.text((xs[1] + xs[4] + w) / 2, yh, "testing: unseen policies, layouts and shapes",
             ha="center", va="center", fontsize=6.6, color="#2a78d6", fontweight="bold")
    fig.text(xs[5] + w / 2, yh, "Stage 2 preview", ha="center", va="center", fontsize=6.6, color="#52514e", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"tasks.{ext}", dpi=400)
    print("wrote", OUT / "tasks.pdf")


if __name__ == "__main__" and sys.argv[1] == "pick":
    pick(sys.argv[2])
if __name__ == "__main__" and sys.argv[1] == "render":
    render()
