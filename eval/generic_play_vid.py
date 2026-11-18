"""Videos of generic play (user 2026-11-18): about 2 minutes per version at real time (one frame per 0.1 s command), episodes cycling
through the training layouts F-O, with captions (version, layout, episode, primitive and phase, failures). v2 ends an episode at its
first failure, as the recorder does. Re-simulates the recorded episodes (same seeds, same agent, same noise).
usage: PNP_VARY=1 PNP_LAYOUTS=FGHIJKLMNO MUJOCO_GL=egl python eval/generic_play_vid.py <out.mp4> v1|v2 [seconds]"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generic_play as G  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

WW, HH, TOP = 640, 480, 44


def main(out, version, seconds=120):
    import imageio_ffmpeg
    import mujoco
    import uncertainty_monitor_dev as um
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=16) if hasattr(ImageFont, "load_default") else None
    snippets = np.load(um.BENCH)["snippets"]; stop = version == "v2"; need = int(seconds * 10)
    w = imageio_ffmpeg.write_frames(str(out), (WW, HH + TOP), fps=10, codec="libx264", quality=6, macro_block_size=1); w.send(None)
    n, ep = 0, 0
    while n < need:
        config = P.CONFIGS[ep % len(P.CONFIGS)] if isinstance(P.CONFIGS, str) else "F"
        config = str(P.CONFIGS)[ep % len(str(P.CONFIGS))]; seed = 110000 + ep // len(str(P.CONFIGS))
        sim = P.PnpSim(config); sim.reset(seed); ag = G.PlayAgent(sim, seed); r = mujoco.Renderer(sim.model, HH, WW); cam = P.camera(mujoco)
        rng = np.random.default_rng([20261118, 17, P.CONFIGS.index(config), int(seed)]); failed = None

        def frame(text2):
            r.update_scene(sim.data, camera=cam); im = Image.new("RGB", (WW, HH + TOP), (250, 250, 248)); im.paste(Image.fromarray(r.render()), (0, TOP))
            d = ImageDraw.Draw(im)
            d.text((10, 4), f"Generic play {version} (no task policy) · layout {config} ({P.CFG[config]['shape']}, {len(P.CFG[config]['nb'])} neighbours) · episode {ep + 1}", fill=(20, 30, 30), font=font)
            d.text((10, 24), text2, fill=(190, 60, 30) if failed else (60, 70, 70), font=font); w.send(np.asarray(im).tobytes())
        for c in range(P.MAX_CHUNKS):
            plan = ag.plan(sim); chunk = plan[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE
            for j in range(8):
                a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
                f, kinds = P.failure(sim); tipped = P.tilts(sim)[0] >= P.TOPPLE_DEG
                if (f or tipped) and failed is None:
                    failed = ", ".join([k.replace("_", " ") for k, v in kinds.items() if v] + (["object tipped"] if tipped else []))
                frame(f"primitive {ag.n_prim}: {ag.kind} ({ag.phase})" + (f"   ·   FAILURE: {failed}" + ("  -> v2 ends the episode here" if stop else "") if failed else "")); n += 1
            if stop and failed:
                break
        for _ in range(10):
            sim.execute(P.hold_action(sim)); frame("settle" + (f"   ·   FAILURE: {failed}" if failed else "")); n += 1
        r.close(); sim.close(); ep += 1
    w.close(); print("wrote", out, "episodes", ep, "frames", n, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 120)
