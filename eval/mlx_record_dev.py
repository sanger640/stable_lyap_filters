"""Fast 200-scene dev set recorder for M5 MLX world-model iteration (g000-g099 x 3 eps, m000-m099 x 2 eps).
Reuses icwm_scenes.py layouts & wm_site.job unchanged; writes to results/program_b/wm_gso/mlx_dev/scenes/.
usage: MUJOCO_GL=glfw PNP_NOBJ=8 PNP_VARY=1 .venv/bin/python eval/mlx_record_dev.py [procs=6]"""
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
PLAN = [(f"g{i:03d}", 3) for i in range(100)] + [(f"m{i:03d}", 2) for i in range(100)]


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    SC.mkdir(parents=True, exist_ok=True)
    todo = [(c, n) for c, n in PLAN if not (SC / f"{c}.npz").exists()]
    if not todo:
        print("ALL_200_SCENES_READY", flush=True)
        return
    need = dict(todo)
    tasks = [(c, IS.SEED0 + i) for c, n in todo for i in range(n)]
    buf = {c: [] for c in need}
    done = 0
    t0 = time.time()
    print(f"mlx_record_dev: {len(todo)} scenes, {len(tasks)} episodes, {procs} workers -> {SC}", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=40) as pool:
        for g in pool.imap_unordered(IS._job, tasks, chunksize=1):
            c = g["config"]
            buf[c].append(g)
            if len(buf[c]) == need[c]:
                s = IS._save(c, buf.pop(c))
                done += 1
                with open(OUT / "record_summary.jsonl", "a") as f:
                    f.write(json.dumps(s) + "\n")
                if done % 10 == 0 or done == len(todo):
                    print(f"scenes {done}/{len(todo)} wall_s {round(time.time() - t0)} last {json.dumps(s)}", flush=True)
    print(f"MLX_DEV_RECORD_DONE scenes={done} wall_s={round(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
