"""Dashboard videos (user 2026-11-15): per layout, the policy alone vs the current best state filter (option a: critic Q at the policy's
next 2 commands, object-relative waypoints), the same varied-scene episodes and noise; a green frame and 'editing' mark every 0.2 s
segment the filter changed. Episodes picked by a fixed rule from the 300-episode run (seeds 130000+): up to 2 where the policy fails and
the filter does not, then 1 where both are fine. Outcomes shown are these re-runs' own.
usage: PNP_VARY=1 JF_LABEL=a python3 eval/pnp_sjf_videos.py <out dir>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_sjf2 as V2  # noqa: E402

J = V2.J; P, W, SD = J.P, J.W, J.SD
S, GAP, TOP, BOT, LEFT = 256, 6, 34, 30, 120
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
NAMES = {"A": "A: box into a gap", "B": "B: tall block by a tall neighbour", "C": "C: cylinder into a corner", "D": "D: box near the table edge", "E": "E: flat block among three"}


def film(config, seed, M, r, cam):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); fr, ed = [], []
    if M is not None:
        M.F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(config), int(seed)])
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE; any_edit = False; cur = False
        for j in range(8):
            if M is not None and j % 2 == 0:
                a2, info = M.F.step(SD.state(sim), P.CONFIGS.index(config), chunk[j:j + 2]); cur = bool(info["edited"])
                if cur:
                    chunk[j:j + 2] = a2.astype(chunk.dtype); any_edit = True
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a); r.update_scene(sim.data, camera=cam); fr.append(r.render().copy()); ed.append(cur)
        if any_edit:
            ex.executed(chunk)
        if ex.phase == "done":
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim)); r.update_scene(sim.data, camera=cam); fr.append(r.render().copy()); ed.append(False)
    return fr, ed, P.outcome(sim)


def picks(config):
    ld = lambda n: {r["ep"]: r for r in map(json.loads, (J.C1.ROLL / f"{n}.jsonl").read_text().splitlines()) if r["config"] == config}
    A, B = ld("vary_smoke_policy"), ld(f"vary_{V2.TAG}_smoke"); eps = sorted(A)
    save = [e for e in eps if A[e]["fail"] and not B[e]["fail"]][:2]; fine = [e for e in eps if not A[e]["fail"] and not B[e]["fail"]][:1]
    return (save + fine + [e for e in eps if e not in save + fine])[:3]


def label(o):
    bad = "neighbour toppled" if o["neighbour_toppled"] else "neighbour off table" if o["neighbour_off_table"] else "object off table" if o["object_off_table"] else None
    return (bad, (240, 128, 121)) if bad else (("placed, nothing disturbed", (111, 207, 151)) if o["success"] else ("not placed", (230, 200, 120)))


def main(dst):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    dst.mkdir(parents=True, exist_ok=True); f1, f2, f3 = ImageFont.truetype(FONT, 16), ImageFont.truetype(FONT, 13), ImageFont.truetype(FONT.replace("Sans.ttf", "Sans-Bold.ttf"), 13)
    M = J.Monitor(); cam = P.camera(mujoco); info = {}
    for config in P.CONFIGS:
        sim = W.cpu_sim(config); r = mujoco.Renderer(sim.model, height=S, width=S); eps = picks(config)
        runs = [(film(config, e, None, r, cam), film(config, e, M, r, cam)) for e in eps]; r.close()
        n = max(max(len(a[0]), len(b[0])) for a, b in runs) + 10; W_, H_ = LEFT + len(eps) * (S + GAP), TOP + 2 * (S + GAP) + BOT
        w = imageio_ffmpeg.write_frames(str(dst / f"filter_{config}.mp4"), (W_, H_), fps=10, codec="libx264", quality=7, macro_block_size=1); w.send(None)
        for t in range(n):
            im = Image.new("RGB", (W_, H_), (20, 24, 23)); d = ImageDraw.Draw(im)
            d.text((8, 8), f"{NAMES[config]}  ·  top: policy alone  ·  bottom: with the safety filter (green = editing)", font=f1, fill=(235, 238, 236))
            d.text((8, TOP + S // 2 - 8), "Policy", font=f3, fill=(200, 205, 202)); d.text((8, TOP + S + GAP + S // 2 - 8), "Filter", font=f3, fill=(111, 207, 151))
            for k, ((fa, ea, oa), (fb, eb, ob)) in enumerate(runs):
                x = LEFT + k * (S + GAP)
                for row, (fr, ed, o) in enumerate(((fa, ea, oa), (fb, eb, ob))):
                    y = TOP + row * (S + GAP); i = min(t, len(fr) - 1); im.paste(Image.fromarray(fr[i]), (x, y))
                    if row == 1 and t < len(fr) and ed[i]:
                        d.rectangle([x, y, x + S - 1, y + S - 1], outline=(90, 220, 130), width=5); d.text((x + 6, y + 6), "editing", font=f3, fill=(120, 240, 150))
                    if t >= len(fr) - 1:
                        txt, col = label(o); d.text((x + 6, y + S - 20), txt, font=f2, fill=col)
            w.send(np.asarray(im).tobytes())
        w.close(); info[config] = [{"seed": int(e), "policy": label(a[2])[0], "filter": label(b[2])[0], "edited_segments": int(sum(b[1]) // 2)} for e, (a, b) in zip(eps, runs)]
        print(config, info[config], flush=True)
    (dst / "filter_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
