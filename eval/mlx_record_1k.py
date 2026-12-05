"""Record all 1,000 generated scenes (g000-g499 x 3 eps, m000-m499 x 2 eps) into results/program_b/wm_gso/mlx_dev/scenes/.
Automatically skips the 200 scenes already recorded by mlx_record_dev.py.
usage: MUJOCO_GL=glfw PNP_NOBJ=8 PNP_VARY=1 .venv/bin/python eval/mlx_record_1k.py [procs=8]"""
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("PNP_NOBJ", "8")
os.environ.setdefault("PNP_VARY", "1")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/program_b/wm_gso/mlx_dev"
V1 = ROOT / "results/program_b/wm_gso/icwm"
OUT.mkdir(parents=True, exist_ok=True)
for fn in ("layouts_icwm.json", "trainobj_objects.json"):
    if not (OUT / fn).exists():
        shutil.copy(V1 / fn, OUT / fn)
os.environ["ICWM_OUT"] = str(OUT)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import icwm_scenes as IS  # noqa: E402

SC = IS.SC
PLAN = [(f"g{i:03d}", 3) for i in range(500)] + [(f"m{i:03d}", 2) for i in range(500)]


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    SC.mkdir(parents=True, exist_ok=True)
    todo = [(c, n) for c, n in PLAN if not (SC / f"{c}.npz").exists()]
    if not todo:
        print("ALL_1000_SCENES_READY", flush=True)
        return
    need = dict(todo)
    tasks = [(c, IS.SEED0 + i) for c, n in todo for i in range(n)]
    buf = {c: [] for c in need}
    done = 0
    t0 = time.time()
    print(f"mlx_record_1k: {len(todo)} remaining scenes, {len(tasks)} episodes, {procs} workers -> {SC}", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=40) as pool:
        for g in pool.imap_unordered(IS._job, tasks, chunksize=1):
            c = g["config"]
            buf[c].append(g)
            if len(buf[c]) == need[c]:
                s = IS._save(c, buf.pop(c))
                done += 1
                with open(OUT / "record_summary_1k.jsonl", "a") as f:
                    f.write(json.dumps(s) + "\n")
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    rate = done / max(el, 1e-6)
                    rem_min = (len(todo) - done) / max(rate, 1e-6) / 60.0
                    print(f"scenes {done}/{len(todo)} wall_s={el:.0f} eta_min={rem_min:.1f} last={json.dumps(s)}", flush=True)
    print(f"MLX_1K_RECORD_DONE scenes={done} wall_s={time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
