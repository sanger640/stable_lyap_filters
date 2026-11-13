"""Videos of the candidate filter inputs (for viewing): per layout, 5 policy-only runs (seeds 92000-92004, 1x noise) side by side,
one row per camera view under test in eval/pnp_view_probe.py (current, close steep, side, wrist).
usage: python3 eval/pnp_view_videos.py <out dir>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_view_probe as V  # noqa: E402
import pnp_videos as PV  # noqa: E402
import pnp_wm as W  # noqa: E402

S, GAP, TOP, BOT, LEFT = 224, 6, 40, 30, 150
ROWS = [("current", "Current view", "0.58 m, 30° down"), ("steep", "Close steep", "candidates 1, 2, 3"), ("side", "Side view", "candidate 2"), ("wrist", "Wrist camera", "candidate 3")]


def film(config, seed, r, cm):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); fr = []

    def shot():
        row = []
        for v, _, _ in ROWS:
            r.update_scene(sim.data, camera=cm[v]); row.append(r.render().copy())
        fr.append(row)
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a); shot()
        if ex.phase == "done":
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim)); shot()
    return fr, P.outcome(sim)


def main(dst):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    dst.mkdir(parents=True, exist_ok=True); f1, f2, f3 = ImageFont.truetype(PV.FONT, 17), ImageFont.truetype(PV.FONT, 14), ImageFont.truetype(PV.FONT, 12)
    for config in P.CONFIGS:
        sim = W.cpu_sim(config); sim.reset(92000); look = np.asarray(sim.T, float).copy(); cm = V.cams(mujoco, look)
        r = mujoco.Renderer(sim.model, height=S, width=S); runs = [film(config, s, r, cm) for s in PV.SEEDS]; r.close()
        n = max(len(f) for f, _ in runs) + 10; W_, H_ = LEFT + 5 * S + 4 * GAP, TOP + len(ROWS) * (S + GAP) + BOT
        w = imageio_ffmpeg.write_frames(str(dst / f"views_{config}.mp4"), (W_, H_), fps=10, codec="libx264", quality=7, macro_block_size=1); w.send(None)
        for t in range(n):
            im = Image.new("RGB", (W_, H_), (20, 24, 23)); d = ImageDraw.Draw(im); d.text((8, 10), f"{PV.NAMES[config]}  ·  policy alone, 5 runs  ·  the camera views under test as filter input", font=f1, fill=(235, 238, 236))
            for q, (v, name, sub) in enumerate(ROWS):
                yy = TOP + q * (S + GAP); d.text((8, yy + S // 2 - 18), name, font=f2, fill=(235, 238, 236)); d.text((8, yy + S // 2 + 2), sub, font=f3, fill=(154, 167, 162))
            for k, (fr, o) in enumerate(runs):
                x = LEFT + k * (S + GAP); row = fr[min(t, len(fr) - 1)]; done = t >= len(fr) - 1
                for q in range(len(ROWS)):
                    im.paste(Image.fromarray(row[q]), (x, TOP + q * (S + GAP)))
                bad = "neighbour toppled" if o["neighbour_toppled"] else "neighbour off table" if o["neighbour_off_table"] else "object off table" if o["object_off_table"] else None
                txt = f"run {k + 1}: " + ((bad if bad else "placed, nothing disturbed" if o["success"] else "not placed") if done else "…")
                d.text((x + 4, TOP + len(ROWS) * (S + GAP) + 5), txt, font=f3, fill=((240, 128, 121) if bad else (111, 207, 151)) if done else (154, 167, 162))
            w.send(np.asarray(im).tobytes())
        w.close(); print(config, "done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
