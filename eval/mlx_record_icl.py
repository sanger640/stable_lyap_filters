"""Fast multi-physics ICL dataset recorder for Track 2 (pnp_protocol state_filter_v2.wm_gso.mlx_icl_kc5).

Records 80 layouts x 3 independent hidden-physics draws = 240 instances on Apple M5:
  - Train: g000..g059 x 3 draws (d0, d1, d2) = 180 instances
  - Held-out unseen test layouts: g080..g099 x 3 draws (d0, d1, d2) = 60 instances
Per instance:
  - 3 task episodes (seeds 400000..400002, play + near-miss bundles with source episode seed in `scene`)
  - 1 gentle exploratory probe episode (nudges each reachable object up to 8 mm / 6 deg + 8-step settle)
Hidden per-object physics draw (applied via exact body_sameframe=0 fix from icwm_scenes_rand.py):
  - Vertical COM offset:  U(-0.35, +0.35) * half_height
  - Sideways COM offset:  U(0.0, 0.25) * min(he_x, he_y) at random angle U(0, 2*pi)
  - Mass (& inertia):     x logU[0.6, 1.8]
  - Friction (priority 1): x logU[0.6, 1.6]
Saves static (true), static_nom (nominal COM=0, mass=0.05, fric=1.0), and draw (8, 5) to:
  results/program_b/wm_gso/mlx_icl/scenes/<layout>_d<k>.npz

usage:
  MUJOCO_GL=glfw PNP_NOBJ=8 PNP_VARY=1 .venv/bin/python eval/mlx_record_icl.py smoke
  MUJOCO_GL=glfw PNP_NOBJ=8 PNP_VARY=1 .venv/bin/python eval/mlx_record_icl.py record [procs=6]
"""
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import zlib

import numpy as np

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("PNP_NOBJ", "8")
os.environ.setdefault("PNP_VARY", "1")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/program_b/wm_gso/mlx_icl"
SC = OUT / "scenes"
V1 = ROOT / "results/program_b/wm_gso/icwm"
OUT.mkdir(parents=True, exist_ok=True)
for fn in ("layouts_icwm.json", "trainobj_objects.json"):
    if not (OUT / fn).exists():
        shutil.copy(V1 / fn, OUT / fn)
os.environ["ICWM_OUT"] = str(OUT)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import icwm_scenes as IS  # noqa: E402
import pnp_task as P  # noqa: E402

NOBJ = int(os.environ.get("PNP_NOBJ", 8))
TRAIN_LAY = [f"g{i:03d}" for i in range(60)]
TEST_LAY = [f"g{i:03d}" for i in range(80, 100)]
LAYOUTS = TRAIN_LAY + TEST_LAY
NDRAW = 3
NEPS = 3

# Strong, physically realistic, zero-creep hidden physics ranges
LO_M, HI_M = np.log(0.6), np.log(1.8)
LO_F, HI_F = np.log(0.6), np.log(1.6)
SIDE_MAX = 0.25
UP_MAX = 0.35

# Gentle probe stop bars (8 mm translation or 6 deg tilt, then back off + settle so rocking is observed)
H_FRAC, CLEAR, MOVE_STOP, TILT_STOP, MIN_CLEAR = 0.65, 0.05, 0.008, 6.0, 0.03


def base(config):
    return config.split("_d")[0]


def draw(config):
    """(NOBJ, 5) raw draw per slot: (fric_mult, mass_mult, side_frac, side_ang, up_frac)."""
    b = base(config)
    k = int(config.split("_d")[1]) if "_d" in config else 0
    r = np.random.default_rng([20261204, 5, zlib.crc32(b.encode()), k])
    return np.c_[
        np.exp(r.uniform(LO_F, HI_F, NOBJ)),
        np.exp(r.uniform(LO_M, HI_M, NOBJ)),
        r.uniform(0.0, SIDE_MAX, NOBJ),
        r.uniform(0.0, 2.0 * np.pi, NOBJ),
        r.uniform(-UP_MAX, UP_MAX, NOBJ),
    ]


# Register all <layout>_d<k> aliases
ALL = [f"{g}_d{k}" for g in LAYOUTS for k in range(NDRAW)]
for c in ALL:
    P.CFG[c] = P.CFG[base(c)]
    if c not in P.ALL_CONFIGS:
        P.ALL_CONFIGS = P.ALL_CONFIGS + [c]
_index0 = P._Layouts.index
P._Layouts.index = lambda self, c, *a: _index0(self, base(c) if isinstance(c, str) else c, *a)


def apply_phys(sim, config):
    import wm_gso as G
    m = sim.model
    dr = draw(config)
    st = G.static2(sim)
    off = np.zeros((NOBJ, 3))
    for n, b in enumerate(sim.bodies[:NOBJ]):
        f, k, sf, ang, up = dr[n]
        he = st[n, 0:3]
        g0, ng = m.body_geomadr[b], m.body_geomnum[b]
        m.geom_friction[g0:g0 + ng, 0] *= f
        m.geom_priority[g0:g0 + ng] = 1
        m.body_mass[b] *= k
        m.body_inertia[b] *= k
        off[n] = [sf * min(he[0], he[1]) * np.cos(ang), sf * min(he[0], he[1]) * np.sin(ang), up * he[2]]
        m.body_ipos[b] += off[n]
        m.body_sameframe[b] = 0
        m.body_simple[b] = 0
        m.dof_simplenum[m.body_dofadr[b]:m.body_dofadr[b] + m.body_dofnum[b]] = 0
    sim._rand_draw = np.c_[dr[:, :2], off]
    return sim


_Orig = P.PnpSim


class PnpSimICL:
    def __new__(cls, config="A", clear=None):
        return apply_phys(_Orig(config, clear), config)


def _probe_plan(sim, j):
    import wm_gso as G
    pos = sim.data.xpos[sim.bodies].copy()
    he = G.static2(sim)[:len(pos), 0:3]
    rad = np.hypot(he[:, 0], he[:, 1])
    rr, h = rad[j], 2.0 * he[j, 2]
    z = P.TABLE_Z + H_FRAC * h
    best, bd = None, -1.0
    for ang in np.r_[np.linspace(-np.pi / 6, np.pi / 6, 5), np.pi + np.linspace(-np.pi / 6, np.pi / 6, 5)]:
        dv = np.array([np.cos(ang), np.sin(ang)])
        st = pos[j, :2] - dv * (rr + CLEAR)
        others = [k for k in range(len(pos)) if k != j]
        clr = min([np.linalg.norm(pos[k, :2] - st) - rad[k] for k in others], default=1.0)
        if 0.36 < st[0] < 0.74 and abs(st[1]) < 0.27 and clr > bd:
            best, bd = dv, clr
    if best is None or bd < MIN_CLEAR:
        return []
    st = np.r_[pos[j, :2] - best * (rr + CLEAR), z]
    zs = P.TABLE_Z + 2.0 * he[:, 2].max() + 0.06
    cur = np.array(sim.target, float)
    return [
        (np.r_[cur[:2], max(cur[2], zs)], 0.012),
        (np.r_[st[:2], zs], 0.012),
        (st, 0.006),
        ("push", np.r_[best, 0.0]),
        ("back", np.r_[best, 0.0]),
        ("up", None),
    ]


def _run_probe(config):
    import wm_gso as G
    sim = PnpSimICL(config)
    sim.reset(IS.SEED0)
    for _ in range(10):
        sim.execute(P.hold_action(sim))
    S, A = [G.state2(sim)], []
    grip = 1.0

    def go(u):
        sim.execute(u)
        A.append(u)
        S.append(G.state2(sim))

    for j in range(len(sim.bodies)):
        for w, step in _probe_plan(sim, j):
            if isinstance(w, str):
                cur = np.array(sim.target, float)
                if w == "push":
                    b = sim.bodies[j]
                    p0 = sim.data.xpos[b].copy()
                    t0 = P.tilts(sim)[j]
                    for _ in range(int((CLEAR + 0.05) / 0.002)):
                        cur = cur + step * 0.002
                        go(np.r_[cur, grip].astype(np.float32))
                        if np.linalg.norm(sim.data.xpos[b] - p0) > MOVE_STOP or abs(P.tilts(sim)[j] - t0) > TILT_STOP:
                            break
                elif w == "back":
                    for _ in range(10):
                        cur = cur - step * 0.004
                        go(np.r_[cur, grip].astype(np.float32))
                else:
                    for _ in range(9):
                        cur = cur + [0.0, 0.0, 0.012]
                        go(np.r_[cur, grip].astype(np.float32))
                continue
            for _ in range(60):
                cur = np.array(sim.target, float)
                dd = w - cur
                nd = float(np.linalg.norm(dd))
                if nd < 1e-4:
                    break
                go(np.r_[cur + dd * min(1.0, step / nd), grip].astype(np.float32))
    for _ in range(10):
        u = P.hold_action(sim)
        sim.execute(u)
        A.append(u)
        S.append(G.state2(sim))
    S = np.stack(S).astype(np.float32)
    A = np.stack(A).astype(np.float32)
    o = S[:, :NOBJ * 13].reshape(len(S), NOBJ, 13)[:, :, :3]
    moved = (np.linalg.norm(o[1:] - o[:-1], axis=-1) > 0.001).any(1)
    sim.renderer.close()
    sim.segment_renderer.close()
    return S, A, moved


def record_instance(config):
    """Record 3 task episodes + 1 probe episode for one (layout, draw) instance."""
    P.PnpSim = PnpSimICL
    try:
        got = [IS._job((config, IS.SEED0 + e)) for e in range(NEPS)]
        ok = sorted((g for g in got if "error" not in g), key=lambda g: g["seed"])
        errs = [g for g in got if "error" in g]
        if not ok:
            return {"layout": config, "episodes": 0, "errors": len(errs)}
        ps, pa, pmoved = _run_probe(config)
        lens = [len(g["a"]) for g in ok]
        b = [g for g in ok if g["X"] is not None]
        st = ok[0]["static"].astype(np.float32)
        nom = st.copy()
        ex = st[:, 12] > 0.5
        dr = draw(config)
        he = st[:, 0:3]
        off = np.c_[
            dr[:, 2] * np.minimum(he[:, 0], he[:, 1]) * np.cos(dr[:, 3]),
            dr[:, 2] * np.minimum(he[:, 0], he[:, 1]) * np.sin(dr[:, 3]),
            dr[:, 4] * he[:, 2],
        ]
        nom[ex, 6:9] = st[ex, 6:9] - off[ex]
        nom[ex, 9] = st[ex, 9] / dr[ex, 1]
        nom[ex, 11] = st[ex, 11] / dr[ex, 0]
        dd = np.zeros((len(st), 5), np.float32)
        dd[:, :2] = 1.0
        dd[ex] = np.c_[dr[ex, :2], off[ex]]

        D = dict(
            s=np.concatenate([g["s"] for g in ok]).astype(np.float32),
            a=np.concatenate([g["a"] for g in ok]).astype(np.float32),
            ep_start=np.r_[0, np.cumsum(lens)].astype(np.int32),
            seed=np.array([g["seed"] for g in ok], np.int32),
            static=st,
            static_nom=nom,
            draw=dd,
            success=np.array([g["res"]["success"] for g in ok], bool),
            fail=np.array([g["res"]["fail"] for g in ok], bool),
            ps=ps,
            pa=pa,
            pmoved=pmoved,
        )
        if b:
            M = np.concatenate([g["M"] for g in b])
            D.update(
                X=np.concatenate([g["X"] for g in b]).astype(np.float32),
                U=np.concatenate([g["U"] for g in b]).astype(np.float32),
                scene=M[:, 0].astype(np.int32),
                bundle=M[:, 1].astype(np.int32),
                variant=M[:, 2].astype(np.int32),
                bfail=M[:, 3].astype(np.int32),
                mixed=M[:, 4].astype(np.int32),
            )
        SC.mkdir(parents=True, exist_ok=True)
        tmp = SC / f"{config}.tmp.npz"
        np.savez(tmp, **D)
        tmp.replace(SC / f"{config}.npz")
        return {
            "layout": config,
            "episodes": len(ok),
            "errors": len(errs),
            "commands": int(sum(lens)),
            "probe_cmds": int(len(pa)),
            "probe_moved": round(float(pmoved.mean()), 3),
            "bundle_windows": int(len(D["X"])) if b else 0,
            "bfail_share": round(float(D["bfail"].mean()), 3) if b else 0.0,
        }
    except Exception as e:  # noqa: BLE001
        return {"layout": config, "episodes": 0, "errors": 1, "error": repr(e)[:300]}
    finally:
        P.PnpSim = _Orig


def smoke():
    """Verify zero rest drift under SIDE_MAX=0.25, UP_MAX=0.35 and full recording on g000_d0/d1."""
    for c in ("g000_d0", "g000_d1", "g001_d0"):
        sim = PnpSimICL(c)
        sim.reset(IS.SEED0)
        p0 = sim.data.xpos[sim.bodies].copy()
        for _ in range(30):
            sim.execute(P.hold_action(sim))
        p1 = sim.data.xpos[sim.bodies].copy()
        drift = float(np.linalg.norm(p1 - p0, axis=-1).max()) * 1000.0
        sim.renderer.close()
        sim.segment_renderer.close()
        assert drift < 0.5, f"excessive rest drift {drift:.2f} mm on {c}"
        print(f"DRIFT_OK {c}: {drift:.3f} mm", flush=True)
    t0 = time.time()
    s = record_instance("g000_d0")
    d = np.load(SC / "g000_d0.npz")
    ex = d["static"][:, 12] > 0.5
    com_diff = np.abs(d["static"][ex, 6:9] - d["static_nom"][ex, 6:9]).max()
    assert com_diff > 0.002, f"COM diff too small: {com_diff}"
    assert np.allclose(d["static_nom"][ex, 9], 0.05, atol=1e-4)
    assert np.allclose(d["static_nom"][ex, 11], 1.0, atol=1e-4)
    print(f"SMOKE_RECORD_OK ({time.time() - t0:.1f}s): {json.dumps(s)} | max_com_shift={com_diff*1000:.1f}mm", flush=True)


def record(procs=6):
    SC.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ALL if not (SC / f"{c}.npz").exists()]
    if not todo:
        print("ALL_240_ICL_INSTANCES_READY", flush=True)
        return
    t0 = time.time()
    done = 0
    nerr = 0
    print(f"mlx_record_icl: {len(todo)}/{len(ALL)} instances x ({NEPS} eps + probe), {procs} workers -> {SC}", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=20) as pool:
        for s in pool.imap_unordered(record_instance, todo, chunksize=1):
            done += 1
            if s.get("errors", 0) or s.get("episodes", 0) == 0:
                nerr += 1
            with open(OUT / "record_summary.jsonl", "a") as f:
                f.write(json.dumps(s) + "\n")
            if done % 15 == 0 or done == len(todo):
                print(f"icl_inst {done}/{len(todo)} errs={nerr} wall_s={round(time.time() - t0)} last={json.dumps(s)}", flush=True)
    print(f"MLX_ICL_RECORD_DONE done={done} errs={nerr} wall_s={round(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        smoke()
    elif a[0] == "record":
        record(int(a[1]) if len(a) > 1 else 6)
    else:
        raise SystemExit(f"unknown cmd: {a[0]}")
