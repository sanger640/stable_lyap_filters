"""Sample videos of the five pick-and-place layouts, policy only (for viewing): 5 episodes per layout side by side (top row: the fixed-camera image given to the filter; bottom row: the latent the filter works on), the first five
seeds of the amendment 8 test set (92000-92004), 1x noise, the fixed camera the filter sees. Outcomes shown are these runs' own.
usage: python3 eval/pnp_videos.py <out dir>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

SEEDS, S, GAP, TOP, BOT = range(92000, 92005), 256, 6, 40, 30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
NAMES = {"A": "A: box into a gap", "B": "B: tall block by a tall neighbour", "C": "C: cylinder into a corner", "D": "D: box near the table edge", "E": "E: flat block among three"}


def film(config, seed, r, cam):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); fr = []

    def shot():
        r.update_scene(sim.data, camera=cam); fr.append(r.render().copy())                      # the 384 x 384 frame the encoder gets
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a); shot()
        if ex.phase == "done":
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim)); shot()
    return fr, P.outcome(sim)


def both(frames, lat):
    """camera frames -> per frame the image (S x S) over the latent the filter works on (28 x 28 x 8; first three components as colours)"""
    from PIL import Image
    z = np.concatenate([np.asarray(lat(np.stack(frames[i:i + 64])), np.float32) for i in range(0, len(frames), 64)])
    out = []
    for f, zz in zip(frames, z):
        a = np.asarray(Image.fromarray(f).resize((S, S), Image.BILINEAR)); c = (np.clip(zz[:, :, :3] / 2.5, -1, 1) * 127 + 128).astype(np.uint8)
        out.append(np.vstack([a, np.zeros((GAP, S, 3), np.uint8), np.asarray(Image.fromarray(c).resize((S, S), Image.NEAREST))]))
    return out


def main(dst):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    dst.mkdir(parents=True, exist_ok=True); cam = P.camera(mujoco); lat = W.Latent(); f1, f2 = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 14); info = {}
    for config in P.CONFIGS:
        sim = W.cpu_sim(config); r = mujoco.Renderer(sim.model, height=384, width=384); runs = [film(config, s, r, cam) for s in SEEDS]; r.close()
        runs = [(both(fr, lat), o) for fr, o in runs]
        n = max(len(f) for f, _ in runs) + 10; W_, H_ = 5 * S + 4 * GAP, TOP + 2 * S + GAP + BOT
        w = imageio_ffmpeg.write_frames(str(dst / f"{config}.mp4"), (W_, H_), fps=10, codec="libx264", quality=7, macro_block_size=1); w.send(None)
        for t in range(n):
            im = Image.new("RGB", (W_, H_), (20, 24, 23)); d = ImageDraw.Draw(im); d.text((8, 10), f"{NAMES[config]}  ·  policy alone, 5 runs  ·  top: camera image given to the filter, bottom: the latent it works on", font=f1, fill=(235, 238, 236))
            for k, (fr, o) in enumerate(runs):
                x = k * (S + GAP); im.paste(Image.fromarray(fr[min(t, len(fr) - 1)]), (x, TOP)); done = t >= len(fr) - 1
                bad = "neighbour toppled" if o["neighbour_toppled"] else "neighbour off table" if o["neighbour_off_table"] else "object off table" if o["object_off_table"] else None
                txt = f"run {k + 1}: " + ((bad if bad else "placed, nothing disturbed" if o["success"] else "not placed") if done else "…")
                d.text((x + 6, TOP + 2 * S + GAP + 7), txt, font=f2, fill=((240, 128, 121) if bad else (111, 207, 151)) if done else (154, 167, 162))
            w.send(np.asarray(im).tobytes())
        w.close(); info[config] = [{"seed": int(s), "success": bool(o["success"]), "fail": bool(o["fail"])} for s, (_, o) in zip(SEEDS, runs)]
        print(config, info[config], flush=True)
    (dst / "info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
