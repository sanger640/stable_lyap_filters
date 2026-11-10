"""Sample videos of the pour and edge-push tasks (exploratory, for viewing): the same episode under the expert alone,
irreversible fragility and plain irreversibility (stage 2's values and gammas), re-run closed loop with the same seeds and
noise streams (eval/edge_filter.py / pour_filter.py episode) and filmed from a side view. A green frame marks chunks the
filter edited. Episodes by a fixed rule on the stage-2 rollouts (seed 20261110): one where the expert fails and plain
irreversibility does not, one where all three fail, one where all three succeed. Outcomes shown are the re-run's own.
usage: python3 eval/task_videos.py edge|pour -> results/program_b/filter_videos/<task>/ep<i>.mp4"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
TASK = sys.argv[1]
CAMS = {"edge": [0.64, 0.0, 0.44, 0.72, 90, -18], "pour": [0.54, 0.03, 0.52, 0.58, 180, -24]}
VALS = {"edge": ("value_ensif16.pt", "value_eirr16.pt"), "pour": ("value_pnsif16.pt", "value_pirr16.pt")}
ARMS = [("policy", "Expert alone", (150, 158, 165)), ("fx", "Irreversible fragility", (235, 150, 60)), ("irr", "Plain irreversibility", (90, 190, 130))]
BAD = {"edge": "fell", "pour": "spill"}; S, GAP, TOP, BOT = 320, 8, 46, 34
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def picks():
    R = {a: {r["ep"]: r for r in map(json.loads, (ROOT / f"results/{TASK}/rollouts/test_{a}.jsonl").read_text().splitlines())} for a, _, _ in ARMS}
    eps = sorted(R["policy"]); b = lambda a, e: bool(R[a][e][BAD[TASK]]); rng = np.random.default_rng(20261110)
    groups = [[e for e in eps if b("policy", e) and not b("irr", e)], [e for e in eps if b("policy", e) and b("fx", e) and b("irr", e)],
              [e for e in eps if not (b("policy", e) or b("fx", e) or b("irr", e)) and R["fx"][e]["success"] and R["irr"][e]["success"] and R["policy"][e]["success"]]]
    return [int(rng.choice(g)) for g in groups]


def film(ep):
    import mujoco
    if TASK == "edge":
        import edge_filter as M
        import edge_task as T
        mk = lambda: T.EdgeSim(); gam = lambda k: json.loads((ROOT / f"results/edge/calib_{k}.json").read_text())["gamma"]
    else:
        import pour_filter as M
        import pour_task as T
        import pour_wm as W
        T.set_bowl(W.BOWL_MM); mk = lambda: T.PourSim(); gam = lambda k: json.loads((ROOT / f"results/pour/calib_{k}.json").read_text())["gamma"]
    g = globals()
    if "_S" not in g:
        sim = mk(); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; v = CAMS[TASK]
        cam.lookat[:] = v[:3]; cam.distance, cam.azimuth, cam.elevation = v[3:]
        g["_S"] = (sim, mujoco.Renderer(sim.model, height=S, width=S), cam, {}); M._SIM = sim
        ex0 = sim.execute
        def execute(a, _e=ex0):
            out = _e(a); sim._r.update_scene(sim.data, camera=sim._c); sim._frames.append(sim._r.render().copy()); return out
        sim.execute = execute; sim._r, sim._c = g["_S"][1], g["_S"][2]
    sim, _, _, F = g["_S"]; out = {}
    for arm, _, _ in ARMS:
        sim._frames = []
        if arm == "policy":
            res = M.episode(ep, None)
        else:
            os.environ["LSF_VALUE_NAME"] = VALS[TASK][arm == "irr"]; os.environ["LSF_CBF_GAMMA"] = str(gam(arm)); M.configure("lfc")
            if arm not in F:
                F[arm] = M.make_filter()
            res = M.episode(ep, F[arm])
        out[arm] = (sim._frames, res)
    return out


def label(res):
    if TASK == "edge":
        return ("box fell off the table", (245, 140, 120)) if res["fell"] else ("success: box at the edge, %d mm overhang" % round(res["overhang_mm"]), (150, 225, 170)) if res["success"] else ("box stopped short", (225, 205, 140))
    return ("spilled %d balls" % res["spilled"], (245, 140, 120)) if res["spill"] else ("success: %d balls in the bowl" % res["in_bowl"], (150, 225, 170)) if res["success"] else ("no spill, %d balls left in the cup" % res["in_cup"], (225, 205, 140))


def compose(ep, runs, dst):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont
    fb, f = ImageFont.truetype(FONT.replace("Sans.ttf", "Sans-Bold.ttf"), 15), ImageFont.truetype(FONT, 13)
    W_, H_ = 3 * S + 4 * GAP, TOP + S + BOT; n = max(len(v[0]) for v in runs.values())
    w = imageio_ffmpeg.write_frames(str(dst / f"ep{ep}.mp4"), (W_, H_), fps=10, codec="libx264", quality=7, macro_block_size=1); w.send(None)
    for t in range(n + 15):
        im = Image.new("RGB", (W_, H_), (18, 22, 26)); d = ImageDraw.Draw(im)
        for i, (arm, name, col) in enumerate(ARMS):
            fr, res = runs[arm]; x = GAP + i * (S + GAP); k = min(t, len(fr) - 1); c = k // 8
            im.paste(Image.fromarray(fr[k]), (x, TOP)); d.text((x + 2, 6), name, font=fb, fill=col)
            edited = arm != "policy" and c < len(res["log"]) and res["log"][c]["intervened"] and t < len(fr)
            d.text((x + 2, 26), "editing" if edited else "", font=f, fill=(120, 230, 150))
            if edited:
                d.rectangle([x, TOP, x + S - 1, TOP + S - 1], outline=(90, 220, 130), width=4)
            if t >= len(fr) - 1:
                txt, tc = label(res); d.text((x + 2, TOP + S + 8), txt, font=f, fill=tc)
        w.send(np.asarray(im).tobytes())
    w.close()


if __name__ == "__main__":
    dst = ROOT / "results/program_b/filter_videos" / TASK; dst.mkdir(parents=True, exist_ok=True); meta = {}
    for ep in picks():
        runs = film(ep); compose(ep, runs, dst)
        meta[ep] = {a: {k: v for k, v in r[1].items() if k != "log"} for a, r in runs.items()}; print(ep, {a: label(r[1])[0] for a, r in runs.items()}, flush=True)
    (dst / "meta.json").write_text(json.dumps(meta, indent=1))
