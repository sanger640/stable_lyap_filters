# Handoff (2026-12-04): Second Thoughts safety filter, world-model route

For an agent continuing this project on the same machine. Read in this order:
1. this file;
2. `docs/AGENT_CONTEXT.md` (the user's standing rules; the 2026-12-04 section on top overrides older lines);
3. `docs/FINDINGS.md` (every result with its source file; never quote results from memory);
4. `results/pnp/pnp_protocol.json` (pre-registrations and results; the world-model work is under `state_filter_v2.wm_gso`).

The previous handoffs (Jenga phase) are in `docs/history/`.

## 1. The project now

- **Task:** a safety filter for pick-and-place (MuJoCo Franka, 5 layouts A-E + clutter + shelf / tote stress tests, held-out
  layouts and objects).
- **How the filter works:** every check, it imagines a move's 2 s futures in 8 perturbed **simulator copies**. If a copy ends in
  a failure, it edits the policy's action by optimisation (no safety-actor fallback, no hand-made primitives).
- **Failure taxonomy:** an object toppling past 20 deg, or falling more than 2 cm below the table. Never recalibrate it.
- **Working filter:** C10g. Its results are in the RSS 2027 Stage 1 paper "Second Thoughts" (`paper/rss2027/`). The Overleaf
  clone is `paper/overleaf/`: commit there, the user pushes it. The paper was pushed 2026-12-03; due Dec 4 AoE.
- **Current research line ("world-model route"):** replace the simulator copies with a learned world model (WM) that predicts
  objects AND hand from privileged state. Never propose perception / real2sim into a simulator.
- **Metric:** R = (F_policy - F_WM) / (F_policy - F_copies), the share of the copies' protection kept, on 9 site layouts x 100
  episodes, with a sign test on discordant episodes.

## 2. Where the world model stands (details and sources in FINDINGS, world-model bullet)

**Closed-loop R (9 site layouts x 100 episodes):**

| Model | R |
|---|---|
| v3 | 0.30 |
| Site-specialised | 0.59 |
| **General model** (v1 trained with a context branch, run with the context zeroed) | **0.64** |
| Plain control (same data, no branch) | 0.53 |

- The general model is `results/program_b/wm_gso/icwm/test/icwm_nocontext.pt`, trained by `eval/wm_icwm.py` on 1,000 generated
  scenes. It is the paper's world-model story.
- **In-context inference of hidden physics: PARKED** (stop rule agreed 2026-12-03). The context memorises scenes, and with 4
  draws per layout it infers nothing.
- **Scanned (GSO-like) objects are the weak spot.** Per-object catch rate 0.44 vs 0.68 for boxes and cylinders.
- **Five shape inputs did not fix scanned objects** (all fine-tuned 20k steps from the 0.64 model; recall 0.37-0.41):
  - box-point graph;
  - pooled hull points;
  - points + physics;
  - shuffled points;
  - contact features.
- **Data scaling** (250 / 500 / 1,000 scenes): boxes saturate by 500; scanned objects rise slowly (0.45 / 0.50 / 0.53).

## 3. Running / next (as of 2026-12-04 ~11:00 EST)

**GPU down: needs a reboot.** The 06:15 unattended upgrade put the NVIDIA user libraries at 580.196 while the kernel module is
580.178, so `torch.cuda.is_available()` is False.

**Queued: from-scratch contact run.** Pre-registered at `wm_gso.contact_features` "from-scratch run":
- v1's exact recipe plus the 21 contact features from the start.
- Script: `eval/wm_icwm_contact.py`. Chain: `results/program_b/wm_gso/icwm_contact/run.sh`.
- The chain waits for CUDA, trains (~16-17 h), and fits each checkpoint into `icwm_contact/fit_s<step>.json`. Log: `icwm_contact/run.log`.
- Nothing starts it automatically. After the reboot, run from the repo root:
  `nohup bash results/program_b/wm_gso/icwm_contact/run.sh > /dev/null 2>&1 &`
  If `run.log` already shows `TRAIN_START`, it has run once and won't restart.
- Compare each checkpoint with v1 at the same step (`results/program_b/wm_gso/icwm_scale/fits_v1.txt`). v1 final per object:
  `points_wm/fit_start.json`.
- **Bar:**
  - pass: scanned >= 0.52 with primitive >= 0.647 and false alarms <= v1 + 3 per 1,000 windows;
  - weaker signal: scanned >= 0.49.
  - Closed loop only with the user's approval.

**Not running:** everything else.

## 4. Where things live

- **World-model code:** `eval/wm_v3.py` (base model), `eval/wm_icwm*.py` (general / in-context models, bake, plain, scale,
  contact), `eval/wm_points.py` (hull points, contact features, per-object fit), `eval/icwm_scenes*.py` (scene generators).
- **Results:** `results/program_b/wm_gso/` (`icwm/`, `icwm_scale/`, `points_wm/`, `shapecheck/`, `site/`).
  - Big `.npz` / `.pt` files are not in git; they are on this disk only.
- **Session tools:** `scripts/session_tools/` holds this session's chain scripts (`fitdiag/`), the closed-loop WM runner and
  analysis (`wmi/`: `wmt_icwm_replay.py`, `icwm_an2.py`), and the sources of the dashboard and map (`dash/`, `map/v2/`).
  - They contain absolute paths to the old session scratchpad (`/tmp/claude-1000/.../scratchpad`), which a reboot clears.
  - A full copy of that scratchpad (data included) is at `/home/corey/wksp/scratchpad_backup/a018206d/`.
- **Research reports:** `reports/` (In-context world model adaptation, Surface point shape world models) and `research_notes/`.
- **Pages:**
  - **Dashboard:** https://claude.ai/artifact/SLYfzDh75p5P6w46HPZ4JK. Source `scripts/session_tools/dash/index.html`.
    - Keep it minimal: headline, one-line takeaway; detail stays in FINDINGS.
  - **Safety Filter Map:** https://claude.ai/artifact/WPeCvHbRyYEV5u1fdXN8pm. Source `scripts/session_tools/map/v2/`.
    - Workflow: append an entry to `updates.json`, run `build_v2.py`, publish `index.html` with `map_data.json`.
  - Both are updated after every result.

## 5. After each result (the user's process)

1. Explain the result with its mechanism.
2. Update the protocol entry, FINDINGS, the dashboard and the map.
3. Run `date` before writing any timestamp.
4. Make one change per run, pre-register it, and smoke-run every arm.
5. Never edit files used by running jobs.
6. Cheapest killing check first.
7. Run design choices by the user before building.
