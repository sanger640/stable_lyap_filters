"""Side-by-side imagined copies at one check: simulator copy vs world-model copy, same seed, same start, the move the filter applied.
Re-runs the episode with the replay filter (wmi_replay.FilterReplay, decisions unchanged); at the target check it judges the applied move
again with both pools while recording every copy's full qpos after each 0.2 s pair (the world model's step), then renders copy K of each.
usage: WMI_MODEL=... [PNP_LAYOUTS=...] python3 wmi_sbs.py <out dir> CFG:SEED:CHUNK:J [...]   (env as wmi_replay.py, MUJOCO_GL=egl)"""
import copy
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wmi_replay as WR  # noqa: E402

R, IB, FW = WR.R, WR.IB, WR.FW
P = R.P
CAP = {}


def _record(sims):
    """instance-level execute wrappers: frame after every 2nd command; returns (frames per sim, undo)"""
    fr = [[] for _ in sims]; undo = []
    for k, s in enumerate(sims):
        had = "execute" in s.__dict__; prev = s.execute; n = [0]

        def ex(u, *a, _p=prev, _k=k, _s=s, _n=n, **kw):
            r = _p(u, *a, **kw); _n[0] += 1
            if _n[0] % 2 == 0:
                fr[_k].append(_s.data.qpos.copy())
            return r
        s.execute = ex; undo.append((s, had, prev))
    def done():
        for s, had, prev in undo:
            if had:
                s.execute = prev
            else:
                s.__dict__.pop("execute", None)
    return fr, done


class FilterSBS(WR.FilterReplay):
    def _judge_rec(self, a, D, pool_key, fn):
        st = copy.deepcopy(self.rng.bit_generator.state); D0 = self.__dict__.get("_inner_D")
        sims = self.__dict__[pool_key][self.cur_sim.config]; fr, done = _record(sims)
        snap = P.snapshot(self.cur_sim)
        try:
            self._inner_D = D; k = fn(); kinds = [IB.scored_failure(s) for s in sims]; tl = [P.tilts(s).tolist() for s in sims]
        finally:
            done(); self.rng.bit_generator.state = st; self._inner_D = D0
        return {"k": int(k), "frames": fr, "kinds": kinds, "tilts": tl, "snap_qpos": None}

    def _edit(self, x, config, a):
        out, res = super()._edit(x, config, a)
        key = (self.cur_sim.config, int(self.cur_key[2]), int(self.cur_key[3]), int(self.cur_key[4]))
        if key in CAP and CAP[key] is None and "sh_k_out" in res:
            D = res["tr_dbest"] / 1000; q0 = self.cur_sim.data.qpos.copy()
            wm = self._judge_rec(out, D, "_cl_sims", lambda: FW.imagine_cl(self, np.asarray(out, np.float32)))
            saved = {k: self.__dict__.get(k) for k in ("_cl_sims",)}; self._cl_sims = self._sh_cl
            try:
                sm = self._judge_rec(out, D, "_cl_sims", lambda: IB.FilterIBE.imagine_cl(self, np.asarray(out, np.float32)))
            finally:
                self._cl_sims = saved["_cl_sims"]
            start = IB.scored_failure(self.cur_sim)
            CAP[key] = {"q0": q0, "wm": wm, "sim": sm, "start": start, "res": {k: v for k, v in res.items() if not isinstance(v, np.ndarray)},
                        "policy": np.asarray(a).tolist(), "applied": np.asarray(out).tolist(), "phase": self.cur_ex.phase}
        return out, res


R.J.Filter = FilterSBS


def render(out, key, cap):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw
    cfg = key[0]; sim = P.PnpSim(cfg); m, d = sim.model, sim.data; r = mujoco.Renderer(m, height=360, width=360); cam = P.camera(mujoco)
    newf = lambda kinds: [q for q in kinds if kinds[q] and not cap["start"][q]]
    sk = [bool(newf(z)) for z in cap["sim"]["kinds"]]; wk = [bool(newf(z)) for z in cap["wm"]["kinds"]]
    K = next((i for i in range(8) if sk[i] and not wk[i]), 0)
    def img(q):
        d.qpos[:] = q; mujoco.mj_forward(m, d); r.update_scene(d, camera=cam); return r.render()
    fs, fw = [cap["q0"]] + cap["sim"]["frames"][K], [cap["q0"]] + cap["wm"]["frames"][K]
    frames = []
    for t in range(max(len(fs), len(fw))):
        a, b = img(fs[min(t, len(fs) - 1)]), img(fw[min(t, len(fw) - 1)])
        canvas = Image.new("RGB", (720 + 12, 360 + 64), (250, 250, 247)); canvas.paste(Image.fromarray(a), (0, 64)); canvas.paste(Image.fromarray(b), (372, 64))
        dr = ImageDraw.Draw(canvas); sec = 0.2 * t
        dr.text((6, 4), f"{cfg} seed {key[1]}  chunk {key[2]} check {key[3] // 2}  ({cap['phase']})  edit {cap['res']['edit_mm']} mm  t = {sec:.1f} s"
                         f"{'  [edited move]' if t <= 1 else '  [policy carries on]' if t <= 6 else '  [hold still]'}", fill=(20, 20, 20))
        dr.text((6, 22), f"SIMULATOR copy {K}: {cap['sim']['k']} of 8 copies fail" + (f"  -> {', '.join(newf(cap['sim']['kinds'][K]))}" if t == len(fs) - 1 else ""), fill=(150, 30, 30))
        dr.text((378, 22), f"WORLD MODEL copy {K}: {cap['wm']['k']} of 8 fail" + (f"  -> {', '.join(newf(cap['wm']['kinds'][K])) or 'no failure'}" if t == len(fw) - 1 else ""), fill=(30, 60, 150))
        dr.text((6, 42), "same start, seed, noise; robot stepped by the simulator in both; right: objects from the world model every 0.2 s", fill=(90, 90, 90))
        frames.append(np.asarray(canvas))
    name = f"{cfg}_{key[1]}_c{key[2]}j{key[3]}.mp4"
    H, Wd = frames[0].shape[:2]; w = imageio_ffmpeg.write_frames(str(out / name), (Wd, H), fps=2.5, macro_block_size=1); w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f))
    w.close()
    Image.fromarray(frames[-1]).save(out / name.replace(".mp4", "_end.png"))
    return name, K, sk, wk


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    keys = [(s.split(":")[0], int(s.split(":")[1]), int(s.split(":")[2]), int(s.split(":")[3])) for s in sys.argv[2:]]
    for k in keys:
        CAP[k] = None
    for cfg, seed in sorted({(k[0], k[1]) for k in keys}):
        M = R.J.Monitor(); row = IB.episode(cfg, seed, M)
        from rss_analyze import v2
        print("episode", cfg, seed, "v2 fail", v2(row), "edited chunks", [c["chunk"] for c in row["log"] if c["intervened"]], flush=True)
    for k in keys:
        if CAP[k] is not None:
            pickle.dump(CAP[k], open(out / f"{k[0]}_{k[1]}_c{k[2]}j{k[3]}.pkl", "wb"))
    summ = {}
    for k in keys:
        cap = CAP[k]
        if cap is None:
            print("NOT CAPTURED", k, flush=True); continue
        name, K, sk, wk = render(out, k, cap)
        newf = lambda kinds: [q for q in kinds if kinds[q] and not cap["start"][q]]
        summ[name] = {"copy_shown": K, "sim_k": cap["sim"]["k"], "wm_k": cap["wm"]["k"], "sim_fail_per_copy": sk, "wm_fail_per_copy": wk,
                      "sim_kinds": [newf(z) for z in cap["sim"]["kinds"]], "wm_kinds": [newf(z) for z in cap["wm"]["kinds"]],
                      "logged": {q: cap["res"].get(q) for q in ("tr_k0", "tr_kbest", "wm_k_out", "sh_k_out", "sh_k_policy_cl", "edit_mm", "grip")}}
        print(name, json.dumps(summ[name]), flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
