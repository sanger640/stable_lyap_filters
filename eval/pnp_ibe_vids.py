"""Imagine-before-editing videos (user 2026-11-16), from pnp_sjf_diagvids.py: same layout; the caption also says when a flag was checked by
imagining the policy carrying on, how many of the 8 copies went wrong, and whether the move passed or was edited.
Original doc: Diagnosis videos (user 2026-11-15): runs where the simulator-trained critic + Adam filter (sjf2a_s20_g99_nc_sim) loses a success or
causes a failure. Per run: top = fixed camera, policy alone (left) vs with the filter (right); bottom = two close cameras on the filter run
(above, side) centred where it edits. Red / green = commanded hand path (policy alone / with the filter), dots = the 2 targets before / after
an edit, green frame = an edited 0.2 s segment. Caption per frame: the policy's phase and the filter's check of the policy's move
(Q of the move vs the bar 0.9 V). Real time (no slow motion); outcomes are these re-runs' own.
usage: PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 python3 eval/pnp_sjf_diagvids.py <out dir> C:seed ..."""
import json
import os
from pathlib import Path
import pickle  # noqa: F401
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_ibe  # noqa: E402,F401  (imagine before editing: patches the filter and the tag)
import pnp_sjf_editvids as EV  # noqa: E402
import pnp_sjf_videos as PV  # noqa: E402

V2 = EV.V2; J = EV.J; P, W, SD = J.P, J.W, J.SD
S, GAP, TOP, BOT = 400, 8, 40, 56
RED, GREEN, INK, BG, AMB = EV.RED, EV.GREEN, EV.INK, EV.BG, (240, 200, 110)


def record(config, seed, M):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); out = []
    if M is not None:
        M.F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(config), int(seed)]); M.F.cur_sim = sim; M.F.cur_ex = ex
    hand = lambda: SD.state(sim)[J.NO * 13:J.NO * 13 + 3].copy()
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE; any_edit = False; edit = None; chk = None; phase = ex.phase
        for j in range(8):
            if j % 2 == 0:
                edit = None; chk = None
                if M is not None:
                    M.F.cur_chunk, M.F.cur_j, M.F.cur_key = chunk.copy(), j, (20261116, P.CONFIGS.index(config), int(seed), c, j)
                    orig = chunk[j:j + 2, :3].copy(); a2, info = M.F.step(SD.state(sim), P.CONFIGS.index(config), chunk[j:j + 2]); chk = info
                    if info["edited"]:
                        chunk[j:j + 2] = a2.astype(chunk.dtype); any_edit = True
                        edit = {"orig": orig, "new": chunk[j:j + 2, :3].copy(), "mm": info["edit_mm"], "start": hand(), "first": True}
            elif edit is not None:
                edit = dict(edit, first=False)
            a = chunk[j].copy(); cmd = a[:3].copy(); a[:3] -= nz[j]; sim.execute(a)
            out.append({"q": sim.data.qpos.copy(), "cmd": cmd, "edit": edit, "chk": chk, "phase": phase, "grip": "closed" if a[3] > 0 else "open"})
        if any_edit:
            ex.executed(chunk)
        if ex.phase == "done":
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim)); out.append({"q": sim.data.qpos.copy(), "cmd": None, "edit": None, "chk": None, "phase": "settle", "grip": ""})
    return out, P.outcome(sim)


def main(dst, runs):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    dst.mkdir(parents=True, exist_ok=True); f1, f2, f3 = (ImageFont.truetype(PV.FONT, s) for s in (17, 13, 15))
    M = J.Monitor(); info = {}; rf = J.C1.ROLL / os.environ.get("VID_ROLL", f"vary_{V2.TAG}_smoke.jsonl"); roll = {(r["config"], r["ep"]): r for r in map(json.loads, rf.read_text().splitlines())} if rf.exists() else {}
    for spec in runs:
        config, seed = spec.split(":"); seed = int(seed)
        sim = W.cpu_sim(config); A, oa = record(config, seed, None); B, ob = record(config, seed, M)
        EV.MODEL[0] = sim.model; d2 = mujoco.MjData(sim.model); r = mujoco.Renderer(sim.model, height=S, width=S)
        starts = [f["edit"]["start"] for f in B if f["edit"] is not None and f["edit"]["first"]] or [B[0]["cmd"]]; L = np.mean(starts, 0); L[2] -= 0.03
        cams = {"fixed": P.camera(mujoco)}
        for k, (el, az) in {"above": (-55.0, P.CAMERA["azimuth"]), "side": (-10.0, P.CAMERA["azimuth"] + 90)}.items():
            c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = L; c.distance, c.elevation, c.azimuth = 0.25, el, az; cams[k] = c
        n = max(len(A), len(B)); WW, HH = 2 * S + GAP, TOP + 2 * S + GAP + BOT
        w = imageio_ffmpeg.write_frames(str(dst / f"ibe_{config}_{seed}.mp4"), (WW, HH), fps=10, codec="libx264", quality=8, macro_block_size=1); w.send(None); last_chk = None
        for t in range(n + 10):
            ia, ib = min(t, len(A) - 1), min(t, len(B) - 1)
            pa, _ = EV.panel(r, d2, mujoco, cams["fixed"], A, ia, None); pb, e = EV.panel(r, d2, mujoco, cams["fixed"], B, ib, A)
            pt, _ = EV.panel(r, d2, mujoco, cams["above"], B, ib, A); ps, _ = EV.panel(r, d2, mujoco, cams["side"], B, ib, A)
            im = Image.new("RGB", (WW, HH), BG); d = ImageDraw.Draw(im)
            for pp, xy in zip((pa, pb, pt, ps), ((0, TOP), (S + GAP, TOP), (0, TOP + S + GAP), (S + GAP, TOP + S + GAP))):
                im.paste(pp, xy)
            d.text((8, 10), f"{PV.NAMES[config]} (seed {seed}) · imagine before editing", font=f1, fill=INK)
            for txt, (x, y) in (("Policy alone", (8, TOP + 8)), ("With the filter + imagination", (S + GAP + 8, TOP + 8)), ("Filter run, close-up above", (8, TOP + S + GAP + 8)), ("Filter run, close-up side", (S + GAP + 8, TOP + S + GAP + 8))):
                d.rectangle([x - 4, y - 2, x + d.textlength(txt, font=f3) + 4, y + 20], fill=BG); d.text((x, y), txt, font=f3, fill=INK)
            fr = B[ib]; last_chk = fr["chk"] or last_chk
            if fr["cmd"] is not None and last_chk is not None:
                ok = last_chk["v0"] > last_chk["thr"]; head = f"phase: {fr['phase']}   Q {last_chk['v0']:+.2f} {'>' if ok else '<='} bar {last_chk['thr']:+.2f}"
                if ok:
                    txt = head + "  ->  passes"
                elif last_chk.get("cleared"):
                    txt = head + "  ->  flagged; imagined 8 copies: 0 went wrong  ->  move passes unedited"; ok = True
                elif "ibe_wrong" in last_chk:
                    txt = head + f"  ->  flagged; imagined: {last_chk['ibe_wrong']} of 8 went wrong  ->  EDIT {last_chk.get('edit_mm', 0):.0f} mm"
                else:
                    txt = head + "  ->  state already lost, no edit"
                d.text((8, TOP + 2 * S + GAP + 8), txt, font=f3, fill=AMB if not ok else INK)
            d.text((8, TOP + 2 * S + GAP + 32), f"t = {0.1 * min(t, n):4.1f} s   red: policy's path   green: with the filter   dots: next 2 targets before (red) / after (green)", font=f2, fill=(200, 205, 202))
            for k, (frr, o) in enumerate(((A, oa), (B, ob))):
                if t >= len(frr) - 1:
                    txt, col = PV.label(o); txt = txt if o["released"] else "never released (time-out)"; d.rectangle([k * (S + GAP) + 4, TOP + S - 28, k * (S + GAP) + 12 + d.textlength(txt, font=f3), TOP + S - 4], fill=BG)
                    d.text((k * (S + GAP) + 8, TOP + S - 26), txt, font=f3, fill=col)
            w.send(np.asarray(im).tobytes())
        w.close(); r.close()
        lg = roll.get((config, seed), {}); info[spec] = {"policy": PV.label(oa)[0], "filter": PV.label(ob)[0] if ob["released"] else "never released", "filter_fail": ob["fail"], "filter_success": ob["success"],
                                                       "matches_logged_run": bool(lg) and lg["fail"] == ob["fail"] and lg["success"] == ob["success"], "edits": sum(1 for f in B if f["edit"] is not None and f["edit"]["first"]),
                                                       "edits_by_phase": {p: sum(1 for f in B if f["edit"] is not None and f["edit"]["first"] and f["phase"] == p) for p in P.PHASES}}
        print(spec, info[spec], flush=True)
    (dst / "ibe_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
