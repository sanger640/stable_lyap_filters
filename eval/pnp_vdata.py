"""World-model data for extra camera views on the varied scenes, with rendering split from encoding (user 2026-11-14).
Render pool (CPU processes, MuJoCo renderer) produces the frames of a selected state for every requested view, exactly the futures
of pnp_wm._data_job (same rng: perception shift + execution snippet, H8 / H15 horizons, FRAME_INDEX frames); ONE GPU process encodes
all frames in large fp16 batches (DINOv2 -> the view's PCA from eval/pnp_views.py) and writes pnp_wm's state-file layout into
results/program_b/pnp_vary_<view>/{train,val}. Also: `enc <view> <tag>` = the latent of every decision of a tag (playv / gatev).
usage: PNP_VARY=1 python3 eval/pnp_vdata.py data <view,view> [procs] | enc <view> <tag>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

VARY = ROOT / "results/program_b/pnp_vary"
_G = {}


def vdir(view):
    d = ROOT / f"results/program_b/pnp_vary_{view}"
    if not d.exists():
        d.mkdir(parents=True); (d / "runs").symlink_to(W.V1 / "runs"); (d / "selection.json").write_text((VARY / "selection.json").read_text())
    return d


def cams(sim, views):
    import mujoco
    import pnp_view_probe as VP
    if (sim.config, tuple(views)) not in _G:
        s2 = P.PnpSim(sim.config); s2.reset(0); look = np.asarray(s2.T, float).copy(); s2.renderer.close(); s2.segment_renderer.close()
        allc = VP.cams(mujoco, look); _G[(sim.config, tuple(views))] = [allc[v] for v in views]
    return _G[(sim.config, tuple(views))]


def render_job(args):
    """one selected state -> per view the frames (1 true start + K perceived starts + K x len(FRAME_INDEX)) uint8, + the metadata"""
    import mujoco
    import lookahead_check as la
    import step3_data as sd
    import uncertainty_monitor_dev as um
    key, split, views = args; e, config, c = key
    sim = W.cpu_sim(config)
    if config not in _G:
        _G[config] = mujoco.Renderer(sim.model, height=384, width=384)
    r = _G[config]; cm = cams(sim, views); snippets = np.load(um.BENCH)["snippets"]
    S = dict(np.load(W.run_file("playv", e, config))); i = int(np.flatnonzero(S["chunk_index"] == c)[0]); plan = S["plan16"][i]
    fr = {v: [] for v in views}

    def shot():
        for v, cc in zip(views, cm):
            r.update_scene(sim.data, camera=cc); fr[v].append(r.render().copy())
    W.restore_rec(sim, S, i); shot(); ds, acts, fut = [], [], {v: [] for v in views}
    starts = {v: [] for v in views}
    for k in range(W.K):
        hz = "H8" if k % 2 == 0 else "H15"; rng = np.random.default_rng([W.SEED, P.CONFIGS.index(config), e, c, k]); j = int(rng.integers(64))
        W.restore_rec(sim, S, i); ds.append(W.perception_shift(sim, rng)); shot()
        cmds = la.horizon_actions(plan, hz, la.noise_for(snippets, j) * W.NOISE)
        for t, a in enumerate(cmds):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                shot()
        acts.append(cmds)
    meta = dict(key=key, split=split, shift=np.stack(ds), actions=np.stack(acts), start=plan[0], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]))
    return meta, {v: np.stack(fr[v]) for v in views}


class Enc:
    def __init__(self, views):
        import torch
        import pour_wm as PW
        from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
        PW._offline_hub(); self.t = torch; self.enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
        self.pca = {v: torch.load(W.V1 / "views" / v / "pca.pt", map_location="cuda") for v in views}

    def __call__(self, frames, view):
        """frames (N, 384, 384, 3) uint8 -> (N, 28, 28, 8) float16, the view's PCA, fp16 DINOv2 in batches of 128"""
        from torchvision.transforms import functional as TF
        t = self.t; p = self.pca[view]; out = []
        for b in range(0, len(frames), 128):
            x = t.as_tensor(frames[b:b + 128], device="cuda").permute(0, 3, 1, 2).half() / 255
            x = (TF.resize(x, [392, 392], antialias=True) - 0.5) / 0.5
            with t.inference_mode(), t.autocast("cuda", dtype=t.float16):
                tok = self.enc.forward(x).float()
            out.append((((tok - p["mean"]) @ p["basis"] - p["z_mean"]) / p["z_std"]).reshape(len(tok), 28, 28, 8).half().cpu().numpy())
        return np.concatenate(out)


def data(views, procs=24):
    import multiprocessing as mp
    import step3_data as sd
    views = views.split(","); sel = sorted(W.load_selection_from(VARY / "selection.json").items()) if hasattr(W, "load_selection_from") else None
    sel = sorted(((int(a), b, int(c)), v) for (a, b, c), v in ((k.split(":"), v) for k, v in json.loads((VARY / "selection.json").read_text()).items()))
    dirs = {v: vdir(v) for v in views}
    for v in views:
        for s in ("train", "val"):
            (dirs[v] / s).mkdir(exist_ok=True)
    todo = [(k, s, views) for k, s in sel if not all((dirs[v] / s / f"ep{k[0]}_{k[1]}_s{k[2]}.npz").exists() for v in views)]
    E = Enc(views); t0 = time.time(); n = 0
    W.log("vdata", views, "states", len(sel), "to do", len(todo), "procs", procs)
    def waves():                                   # bounded in-flight work: rendered frames are ~140 MB per state (RAM OOM on 2026-11-14)
        for w0 in range(0, len(todo), 2 * procs):
            yield from pool.imap_unordered(render_job, todo[w0:w0 + 2 * procs], chunksize=1)
    with mp.get_context("spawn").Pool(procs) as pool:
        for meta, fr in waves():
            (e, c, k), s = meta["key"], meta["split"]
            for v in views:
                z = E(fr[v], v); K = W.K
                out = dirs[v] / s / f"ep{e}_{c}_s{k}.npz"; tmp = out.with_suffix(".tmp.npz")
                np.savez(tmp, z0=z[0], z0k=z[1:1 + K], z=z[1 + K:].reshape(K, len(sd.FRAME_INDEX), 28, 28, 8), shift=meta["shift"], actions=meta["actions"],
                         start=meta["start"], phase=meta["phase"], fail0=meta["fail0"], frame_index=np.array(sd.FRAME_INDEX)); tmp.replace(out)
            n += 1
            if n % 250 == 0:
                W.log("vdata", n, "/", len(todo), "states, wall", round(time.time() - t0), "s")
    W.log("vdata done", n, "wall_s", round(time.time() - t0, 1))


def enc(view, tag):
    """the latent of every decision of a tag from one view -> pnp_vary_<view>/enc/<tag>.npz (rows as pnp_wm.encode)"""
    import mujoco
    E = Enc([view]); out = vdir(view) / "enc"; out.mkdir(exist_ok=True); Z, meta = [], []; rend = {}
    for e, c, p in W.episodes(tag):
        sim = W.cpu_sim(c); r = rend.setdefault(c, mujoco.Renderer(sim.model, height=384, width=384)); cc = cams(sim, [view])[0]; S = dict(np.load(p)); fr = []
        for i in range(len(S["chunk_index"])):
            W.restore_rec(sim, S, i); r.update_scene(sim.data, camera=cc); fr.append(r.render().copy()); meta.append((e, P.CONFIGS.index(c), i))
        Z.append(E(np.stack(fr), view))
    np.savez(out / f"{tag}.npz", z=np.concatenate(Z), meta=np.array(meta)); W.log("vdata enc", view, tag, len(meta))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "data":
        data(a[1], int(a[2]) if len(a) > 2 else 24)
    elif a[0] == "enc":
        enc(a[1], a[2])
