"""Edit close-ups for the dashboard (user 2026-11-15): one run per layout (the first run where the policy fails and the filter does not,
same fixed rule as pnp_sjf_videos.py). Top row: fixed camera, policy alone vs with the filter. Bottom row (visualisation only, not
filter inputs): two close cameras centred on where the filter edits, from above-front and from the side, showing the filter run.
Overlays: red = the hand's commanded path of the policy alone, green = with the filter (last 3 s); on each edited 0.2 s segment the
policy's two planned targets (red dots) and the edited ones (green dots). Edited segments are frozen briefly then play 8x slower.
Runs are recorded once (joint positions per 0.1 s command) and rendered afterwards from the saved states.
usage: PNP_VARY=1 JF_LABEL=a python3 eval/pnp_sjf_editvids.py <out dir>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_sjf2 as V2  # noqa: E402
import pnp_sjf_videos as PV  # noqa: E402

J = V2.J; P, W, SD = J.P, J.W, J.SD
S, GAP, TOP, BOT, SLOW, FREEZE, TRAIL, CLOSE = 400, 8, 40, 34, 8, 6, 30, 0.2
RED, GREEN, INK, BG = (235, 87, 87), (80, 220, 120), (235, 238, 236), (20, 24, 23)


def record(config, seed, M):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); out = []
    if M is not None:
        M.F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(config), int(seed)])
    hand = lambda: SD.state(sim)[J.NO * 13:J.NO * 13 + 3].copy()
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE; any_edit = False; edit = None
        for j in range(8):
            if j % 2 == 0:
                edit = None
                if M is not None:
                    orig = chunk[j:j + 2, :3].copy(); a2, info = M.F.step(SD.state(sim), P.CONFIGS.index(config), chunk[j:j + 2])
                    if info["edited"]:
                        chunk[j:j + 2] = a2.astype(chunk.dtype); any_edit = True
                        edit = {"orig": orig, "new": chunk[j:j + 2, :3].copy(), "mm": info["edit_mm"], "start": hand(), "first": True}
                elif False:
                    pass
            elif edit is not None:
                edit = dict(edit, first=False)
            a = chunk[j].copy(); cmd = a[:3].copy(); a[:3] -= nz[j]; sim.execute(a); out.append({"q": sim.data.qpos.copy(), "cmd": cmd, "edit": edit})
        if any_edit:
            ex.executed(chunk)
        if ex.phase == "done":
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim)); out.append({"q": sim.data.qpos.copy(), "cmd": None, "edit": None})
    return out, P.outcome(sim)


def glcam(r):
    c = r.scene.camera[0]; o = {k: np.array(getattr(c, k), float) for k in ("pos", "forward", "up")}
    o |= {k: float(getattr(c, k)) for k in ("frustum_center", "frustum_bottom", "frustum_top", "frustum_near")}
    o["frustum_width"] = float(c.frustum_width) or (o["frustum_top"] - o["frustum_bottom"]) / 2
    return o


def proj(c, p):
    v = np.asarray(p, float) - c["pos"]; f = c["forward"] / np.linalg.norm(c["forward"]); u = c["up"] / np.linalg.norm(c["up"]); rt = np.cross(f, u)
    z = v @ f; x, y = (v @ rt) * c["frustum_near"] / z, (v @ u) * c["frustum_near"] / z
    return ((x - (c["frustum_center"] - c["frustum_width"])) / (2 * c["frustum_width"]) * S, (c["frustum_top"] - y) / (c["frustum_top"] - c["frustum_bottom"]) * S)


def panel(r, d2, mujoco, cam, run, i, other):
    """render run[i] from its saved joint positions with camera cam; red path = other (policy alone) or run itself, green = run"""
    from PIL import Image, ImageDraw
    d2.qpos[:] = run[i]["q"]; mujoco.mj_forward(r.model if hasattr(r, "model") else None, d2) if False else mujoco.mj_forward(MODEL[0], d2)
    r.update_scene(d2, camera=cam); im = Image.fromarray(r.render().copy()); g = glcam(r); d = ImageDraw.Draw(im)
    path = lambda rr: [proj(g, rr[k]["cmd"]) for k in range(max(0, i + 1 - TRAIL), min(i + 1, len(rr))) if rr[k]["cmd"] is not None]
    for rr, col in ((other if other is not None else run, RED), (run if other is not None else None, GREEN)):
        if rr is not None:
            pts = path(rr)
            if len(pts) > 1:
                d.line(pts, fill=col, width=3)
    e = run[i]["edit"] if other is not None else None
    if e is not None:
        s0 = proj(g, e["start"]); po = [s0] + [proj(g, p) for p in e["orig"]]; pn = [s0] + [proj(g, p) for p in e["new"]]
        d.line(po, fill=RED, width=2); d.line(pn, fill=GREEN, width=2)
        for a, b in zip(po[1:], pn[1:]):
            d.ellipse([a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5], fill=RED); d.ellipse([b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5], fill=GREEN)
        d.rectangle([0, 0, S - 1, S - 1], outline=GREEN, width=6)
    return im, e


MODEL = [None]


def main(dst):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    dst.mkdir(parents=True, exist_ok=True); f1, f2, f3 = (ImageFont.truetype(PV.FONT, s) for s in (17, 13, 15))
    M = J.Monitor(); info = {}
    for config in P.CONFIGS:
        sim = W.cpu_sim(config); seed = PV.picks(config)[0]; A, oa = record(config, seed, None); B, ob = record(config, seed, M)
        MODEL[0] = sim.model; d2 = mujoco.MjData(sim.model); r = mujoco.Renderer(sim.model, height=S, width=S)
        starts = [f["edit"]["start"] for f in B if f["edit"] is not None and f["edit"]["first"]]; L = np.mean(starts, 0); L[2] -= 0.03
        cams = {"fixed": P.camera(mujoco)}
        for k, (el, az) in {"above": (-55.0, P.CAMERA["azimuth"]), "side": (-10.0, P.CAMERA["azimuth"] + 90)}.items():
            c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = L; c.distance, c.elevation, c.azimuth = CLOSE, el, az; cams[k] = c
        n = max(len(A), len(B)); WW, HH = 2 * S + GAP, TOP + 2 * S + GAP + BOT
        w = imageio_ffmpeg.write_frames(str(dst / f"edits_{config}.mp4"), (WW, HH), fps=10, codec="libx264", quality=8, macro_block_size=1); w.send(None); nf = 0
        for t in range(n + 15):
            ia, ib = min(t, len(A) - 1), min(t, len(B) - 1)
            pa, _ = panel(r, d2, mujoco, cams["fixed"], A, ia, None); pb, e = panel(r, d2, mujoco, cams["fixed"], B, ib, A)
            pt, _ = panel(r, d2, mujoco, cams["above"], B, ib, A); ps, _ = panel(r, d2, mujoco, cams["side"], B, ib, A)
            im = Image.new("RGB", (WW, HH), BG); d = ImageDraw.Draw(im)
            for pp, xy in zip((pa, pb, pt, ps), ((0, TOP), (S + GAP, TOP), (0, TOP + S + GAP), (S + GAP, TOP + S + GAP))):
                im.paste(pp, xy)
            d.text((8, 10), f"{PV.NAMES[config]} (seed {seed})", font=f1, fill=INK)
            for txt, (x, y) in (("Policy alone", (8, TOP + 8)), ("With the safety filter", (S + GAP + 8, TOP + 8)), ("Filter run, close-up from above", (8, TOP + S + GAP + 8)), ("Filter run, close-up from the side", (S + GAP + 8, TOP + S + GAP + 8))):
                d.rectangle([x - 4, y - 2, x + d.textlength(txt, font=f3) + 4, y + 20], fill=BG); d.text((x, y), txt, font=f3, fill=INK)
            if e is not None:
                txt = f"EDIT {e['mm']:.0f} mm  ·  slow motion {SLOW}x"; d.rectangle([S + GAP + 4, TOP + 32, S + GAP + 12 + d.textlength(txt, font=f3), TOP + 54], fill=BG); d.text((S + GAP + 8, TOP + 34), txt, font=f3, fill=GREEN)
            d.text((8, TOP + 2 * S + GAP + 9), f"t = {0.1 * min(t, n):4.1f} s   red: policy's path   green: with the filter   dots: next 2 targets before (red) / after (green) the edit", font=f2, fill=(200, 205, 202))
            for k, (fr, o) in enumerate(((A, oa), (B, ob))):
                if t >= len(fr) - 1:
                    txt, col = PV.label(o); d.rectangle([k * (S + GAP) + 4, TOP + S - 28, k * (S + GAP) + 12 + d.textlength(txt, font=f3), TOP + S - 4], fill=BG); d.text((k * (S + GAP) + 8, TOP + S - 26), txt, font=f3, fill=col)
            reps = 1 if e is None else SLOW + (FREEZE if e["first"] else 0)
            for _ in range(reps):
                w.send(np.asarray(im).tobytes()); nf += 1
        w.close(); r.close()
        info[config] = {"seed": int(seed), "policy": PV.label(oa)[0], "filter": PV.label(ob)[0], "edits_mm": [f["edit"]["mm"] for f in B if f["edit"] is not None and f["edit"]["first"]], "seconds": nf / 10}
        print(config, info[config], flush=True)
    (dst / "edits_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
