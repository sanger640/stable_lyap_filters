"""Counterfactual branch videos (user 2026-11-15, item 1's visual part): per layout, the recorded option a edit that lowers the true risk
most (rest test, prevented episodes first), one noisy copy where the policy's branch fails and the edited one does not. Both branches start
from the SAME saved state with the SAME noise draws: left = the policy's 2 commands, right = the filter's 2 commands; then both continue
with the policy alone to the end (no more filtering). Top row: fixed camera; bottom row: close side camera on the edit point.
Red / green lines = commanded hand path of each branch (both drawn on both panels); the first 0.2 s (the edited move) plays 8x slower.
Captions give the share of the 16 copies that fail in each branch (cf_rows.json).
usage: PNP_VARY=1 JF_LABEL=a python3 eval/pnp_sjf_cfvids.py <out dir>"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_sjf_cf as CF  # noqa: E402
import pnp_sjf_editvids as EV  # noqa: E402
import pnp_sjf_videos as PV  # noqa: E402

J = CF.J; P, W = J.P, J.W
S, GAP, TOP, BOT, SLOW = 400, 8, 40, 34, 8
RED, GREEN, INK, BG = EV.RED, EV.GREEN, EV.INK, EV.BG
SRC = J.BASE / "sjf2a" / "cf"


def branch_rec(e, cmds2, k):
    """CF.branch 'rest' with the per-command joint positions and commanded targets kept"""
    import uncertainty_monitor_dev as um
    sn = np.load(um.BENCH)["snippets"]; sim = W.cpu_sim(e["config"]); P.restore(sim, e["snap"]); ex0 = pickle.loads(e["ex"])
    rng = np.random.default_rng([20261115, P.CONFIGS.index(e["config"]), e["ep"], e["chunk"], e["j"], k])
    nz = sn[rng.integers(len(sn))] * W.NOISE; j = e["j"]; sent = e["sent"].copy(); sent[j:j + 2] = cmds2; sent[j + 2:] = e["policy_chunk"][j + 2:]
    ex = ex0.clone(ex0.state(), np.random.default_rng(rng.integers(2 ** 31))); out = [{"q": sim.data.qpos.copy(), "cmd": sim.target.copy(), "first": True}]
    for i in range(j, 8):
        a = sent[i].copy(); cmd = a[:3].copy(); a[:3] -= nz[i]; sim.execute(a); out.append({"q": sim.data.qpos.copy(), "cmd": cmd, "first": i < j + 2})
    ex.executed(sent)
    if ex.phase != "done":
        for c in range(e["chunk"] + 1, P.MAX_CHUNKS):
            chunk = ex.plan(sim)[:8]; nz = sn[rng.integers(len(sn))] * W.NOISE
            for i in range(8):
                a = chunk[i].copy(); cmd = a[:3].copy(); a[:3] -= nz[i]; sim.execute(a); out.append({"q": sim.data.qpos.copy(), "cmd": cmd, "first": False})
            if ex.phase == "done":
                break
    for _ in range(CF.SETTLE):
        sim.execute(P.hold_action(sim)); out.append({"q": sim.data.qpos.copy(), "cmd": None, "first": False})
    return out, P.outcome(sim)


def pick(E, rows, config):
    idx = [i for i, r in enumerate(rows) if r["config"] == config]
    key = lambda i: (rows[i]["episode"] == "prevented", rows[i]["rest_orig"] - rows[i]["rest_new"], rows[i]["now_orig"] - rows[i]["now_new"])
    for i in sorted(idx, key=key, reverse=True)[:6]:
        for k in range(CF.COPIES):
            A, oa = branch_rec(E[i], E[i]["orig"], k); B, ob = branch_rec(E[i], E[i]["new"], k)
            if oa["fail"] and not ob["fail"]:
                return i, k, (A, oa), (B, ob)
    return None


def main(dst):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    dst.mkdir(parents=True, exist_ok=True); f1, f2, f3 = (ImageFont.truetype(PV.FONT, s) for s in (17, 13, 15))
    E = pickle.load(open(SRC / "edits.pkl", "rb")); rows = json.load(open(SRC / "cf_rows.json")); info = {}
    for config in P.CONFIGS:
        got = pick(E, rows, config)
        if got is None:
            print(config, "no copy with policy-fails / edit-fine", flush=True); continue
        i, k, (A, oa), (B, ob) = got; e, r = E[i], rows[i]; sim = W.cpu_sim(config); EV.MODEL[0] = sim.model
        d2 = mujoco.MjData(sim.model); rd = mujoco.Renderer(sim.model, height=S, width=S)
        L = A[0]["cmd"].copy(); L[2] -= 0.03; side = mujoco.MjvCamera(); side.type = mujoco.mjtCamera.mjCAMERA_FREE; side.lookat[:] = L
        side.distance, side.elevation, side.azimuth = 0.25, -15.0, P.CAMERA["azimuth"] + 90; cams = {"fixed": P.camera(mujoco), "side": side}

        def panel(run, other, t, cam, col, ocol):
            ii = min(t, len(run) - 1); d2.qpos[:] = run[ii]["q"]; mujoco.mj_forward(sim.model, d2); rd.update_scene(d2, camera=cam)
            im = Image.fromarray(rd.render().copy()); g = EV.glcam(rd); d = ImageDraw.Draw(im)
            for rr, cc, w in ((other, ocol, 2), (run, col, 3)):
                pts = [EV.proj(g, rr[q]["cmd"]) for q in range(min(t + 1, len(rr))) if rr[q]["cmd"] is not None]
                if len(pts) > 1:
                    d.line(pts, fill=cc, width=w)
            return im, run[ii]["first"]
        n = max(len(A), len(B)); WW, HH = 2 * S + GAP, TOP + 2 * S + GAP + BOT
        w = imageio_ffmpeg.write_frames(str(dst / f"branch_{config}.mp4"), (WW, HH), fps=10, codec="libx264", quality=8, macro_block_size=1); w.send(None)
        for t in range(n + 15):
            pa, fa = panel(A, B, t, cams["fixed"], RED, GREEN); pb, _ = panel(B, A, t, cams["fixed"], GREEN, RED)
            sa, _ = panel(A, B, t, cams["side"], RED, GREEN); sb, _ = panel(B, A, t, cams["side"], GREEN, RED)
            im = Image.new("RGB", (WW, HH), BG); d = ImageDraw.Draw(im)
            for pp, xy in zip((pa, pb, sa, sb), ((0, TOP), (S + GAP, TOP), (0, TOP + S + GAP), (S + GAP, TOP + S + GAP))):
                im.paste(pp, xy)
            d.text((8, 10), f"{PV.NAMES[config]} · same state, same noise · the policy alone after the first 0.2 s", font=f1, fill=INK)
            for txt, col, (x, y) in ((f"Policy's move: {r['rest_orig']}/16 copies fail", RED, (8, TOP + 8)), (f"Filter's edit ({e['edit_mm']:.0f} mm): {r['rest_new']}/16 fail", GREEN, (S + GAP + 8, TOP + 8))):
                d.rectangle([x - 4, y - 2, x + d.textlength(txt, font=f3) + 4, y + 20], fill=BG); d.text((x, y), txt, font=f3, fill=col)
            if fa and t > 0:
                txt = f"the 0.2 s that differs · slow motion {SLOW}x"; d.rectangle([4, TOP + 32, 12 + d.textlength(txt, font=f3), TOP + 54], fill=BG); d.text((8, TOP + 34), txt, font=f3, fill=INK)
            d.text((8, TOP + 2 * S + GAP + 9), f"t = {0.1 * min(t, n):4.1f} s after the edit   red: path after the policy's move   green: path after the edit   bottom: close side view", font=f2, fill=(200, 205, 202))
            for kk, (fr, o) in enumerate(((A, oa), (B, ob))):
                if t >= len(fr) - 1:
                    txt, col = PV.label(o); d.rectangle([kk * (S + GAP) + 4, TOP + S - 28, kk * (S + GAP) + 12 + d.textlength(txt, font=f3), TOP + S - 4], fill=BG); d.text((kk * (S + GAP) + 8, TOP + S - 26), txt, font=f3, fill=col)
            for _ in range(SLOW if (fa and t > 0) else 1):
                w.send(np.asarray(im).tobytes())
        w.close(); rd.close()
        info[config] = {"seed": e["ep"], "chunk": e["chunk"], "phase": e["phase"], "edit_mm": e["edit_mm"], "copy": k, "rest_fail_of16": [r["rest_orig"], r["rest_new"]], "now_fail_of16": [r["now_orig"], r["now_new"]]}
        print(config, info[config], flush=True)
    (dst / "branch_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
