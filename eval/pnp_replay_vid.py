"""Side-by-side videos for the split-robustness ideas (user 2026-11-22: explain each result with a video). Re-runs one episode through the exact
evaluation code (pnp_ibe's episode via the chosen wrapper: pnp_rss / pnp_margin / pnp_randphys, the arm's RSS_* switches in the environment)
and records the real simulator's state after every 0.1 s command, then renders two recorded arms side by side (fixed camera, real time).
The episode's own log gives the caption: what the critic said and what the 8 imagined copies said at each 0.2 s check.
Record with the cluster's settings (RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES=) so the re-run should match the logged cluster episode; the info file
says whether it did.
usage: <best_filter_env> PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C100g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= [RSS_*] \\
         python eval/pnp_replay_vid.py rec <module> <out.pkl> <config:seed> ...
       MUJOCO_GL=egl python eval/pnp_replay_vid.py render <out dir> <title> <a.pkl> <label a> <b.pkl> <label b> <config:seed> ..."""
import importlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")


def rec(mod, out, specs):
    M_ = importlib.import_module(mod); I = M_.I if hasattr(M_, "I") else M_; J, W, P = I.J, I.W, I.P
    margin = mod == "pnp_margin"; M = J.C1.Monitor(); res = {}
    for spec in specs:
        config, seed = spec.split(":"); seed = int(seed); sim = W.cpu_sim(config); frames = []; ex0 = type(sim).execute

        def ex(a, _s=sim, _f=frames, _e=ex0):
            r = _e(_s, a); _f.append(_s.data.qpos.copy()); return r
        sim.execute = ex
        try:
            row = J.C1.episode(config, seed, M)
        finally:
            del sim.execute
        res[spec] = {"qpos": np.array(frames), "row": row, "margin": margin}
        print(spec, "fail", row["fail"], "success", row["success"], "edited chunks", row["chunks_intervened"], flush=True)
    Path(out).write_bytes(pickle.dumps(res))


def caption(chk, margin):
    """the first check stops at the first failing copy, so a nonzero count there means 'at least 1'; tr_kbest = the best try of the edit search.
    The critic's verdict is v0 > thr (a check the critic passes has no imagination keys); 'passed' belongs to the edit search, not the critic."""
    if chk is None:
        return "", False
    w = chk.get("ibe_wrong")
    if w is None:
        if chk["v0"] > chk["thr"]:
            return "critic: safe -> move passes", False
        if chk.get("edited"):
            return f"critic flagged; no imagined copies to check -> EDIT {chk.get('edit_mm', 0):.0f} mm", True
        return "critic flagged (no imagination run)", True
    if margin:
        s = ">= 1 of 8 copies fail at 1x noise" if w // 9 else f"0 of 8 fail at 1x, {w % 9} of 8 at 3x noise"
        kb = lambda k: f"{k // 9} of 8 at 1x, {k % 9} at 3x"
    else:
        s = ">= 1 of 8 copies fail" if w else "0 of 8 copies fail"
        kb = lambda k: f"{k} of 8"
    if not w:
        return f"critic flagged; imagined: {s} -> move passes", False
    k = chk.get("tr_kbest", 0)
    if chk.get("edited"):
        return f"critic flagged; imagined: {s} -> EDIT {chk.get('edit_mm', 0):.0f} mm (now {kb(k)} fail)", True
    return f"critic flagged; imagined: {s} -> no better edit (best try {kb(k)} fail), move passes", True


def render(dst, title, a_pkl, la, b_pkl, lb, specs):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    import pnp_task as P
    from rss_analyze import v2
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; f1, f2, f3 = (ImageFont.truetype(FONT, s) for s in (17, 13, 14))
    S, GAP, TOP, BOT = 480, 8, 40, 100; BG, INK, AMB, RED, GRN = (24, 27, 30), (235, 238, 236), (240, 200, 110), (235, 110, 100), (120, 210, 140)
    A, B = (pickle.loads(Path(p).read_bytes()) for p in (a_pkl, b_pkl)); dst.mkdir(parents=True, exist_ok=True); info = {}
    for spec in specs:
        config, seed = spec.split(":"); sim = P.PnpSim(config); m = sim.model; d = mujoco.MjData(m); r = mujoco.Renderer(m, height=S, width=S); cam = P.camera(mujoco)
        arms = [A[spec], B[spec]]; n = max(len(x["qpos"]) for x in arms); WW, HH = 2 * S + GAP, TOP + S + BOT
        name = "".join(ch if ch.isalnum() else "_" for ch in title.split(",")[0].strip()).strip("_").replace("__", "_") + f"_{config}_{seed}.mp4"
        w = imageio_ffmpeg.write_frames(str(dst / name), (WW, HH), fps=10, codec="libx264", quality=8, macro_block_size=1); w.send(None)
        last = [("", False), ("", False)]
        for t in range(n + 15):
            im = Image.new("RGB", (WW, HH), BG); dr = ImageDraw.Draw(im)
            for k, (x, lab) in enumerate(zip(arms, (la, lb))):
                i = min(t, len(x["qpos"]) - 1); d.qpos[:] = x["qpos"][i]; mujoco.mj_forward(m, d); r.update_scene(d, cam); px = Image.fromarray(r.render())
                c, j = divmod(i, 8); log = x["row"]["log"]; chk = None; seg_edit = False
                if c < len(log) and i < 8 * len(log):
                    ch = log[c]["checks"]; chk = ch[j // 2] if j // 2 < len(ch) else None; seg_edit = bool(chk and chk.get("edited"))
                    if j % 2 == 0:
                        last[k] = caption(chk, x["margin"])
                elif i >= 8 * len(log):
                    last[k] = ("settling", False)
                X = k * (S + GAP); im.paste(px, (X, TOP))
                if seg_edit:
                    dr.rectangle([X, TOP, X + S - 1, TOP + S - 1], outline=GRN, width=5)
                dr.rectangle([X + 4, TOP + 4, X + 12 + dr.textlength(lab, font=f3), TOP + 26], fill=BG); dr.text((X + 8, TOP + 6), lab, font=f3, fill=INK)
                if t >= len(x["qpos"]) - 1:
                    row = x["row"]; bad = v2(row); txt = ("FAILED: " + ("neighbour toppled" if row["neighbour_toppled"] else "object / neighbour off the table" if row["neighbour_off_table"] or row["object_off_table"] else "object tipped over")) if bad else ("success" if row["success"] else "safe, task not done")
                    dr.rectangle([X + 4, TOP + S - 30, X + 12 + dr.textlength(txt, font=f1), TOP + S - 4], fill=BG); dr.text((X + 8, TOP + S - 28), txt, font=f1, fill=RED if bad else GRN)
                txt, hot = last[k]; lines = [""]
                for wd in txt.split():
                    lines[-1:] = [lines[-1] + " " + wd] if dr.textlength(lines[-1] + " " + wd, font=f2) < S - 14 else [lines[-1], wd]
                for q, ln in enumerate(lines):
                    dr.text((X + 6, TOP + S + 6 + 18 * q), ln.strip(), font=f2, fill=AMB if hot else INK)
            dr.text((8, 10), f"{title}   ·   layout {config}, seed {seed}", font=f1, fill=INK)
            dr.text((8, TOP + S + 78), f"t = {0.1 * min(t, n):4.1f} s   green frame: the filter edited this 0.2 s   real time", font=f2, fill=(170, 175, 172))
            w.send(np.asarray(im).tobytes())
        w.close(); r.close()
        info[spec] = {"video": name, **{lab: {"fail_v2": v2(x["row"]), "success": x["row"]["success"], "edited_chunks": x["row"]["chunks_intervened"]} for lab, x in zip((la, lb), arms)}}
        print(spec, info[spec], flush=True)
    p = dst / "info.json"; old = json.loads(p.read_text()) if p.exists() else {}; old.update({f"{title} {k}": v for k, v in info.items()}); p.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "rec":
        rec(a[1], a[2], a[3:])
    else:
        render(Path(a[1]), a[2], a[3], a[4], a[5], a[6], a[7:])
