# Session tools (copied 2026-12-04 from the agent's session scratchpad)

The agent's session scratchpad was `/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad`.
These copies keep the code in git; `/tmp` is cleared on reboot. Many scripts still use absolute paths into that scratchpad,
so point them at the new location before rerunning. A full copy, data included, is at `/home/corey/wksp/scratchpad_backup/a018206d/`.

- `wmi/`: closed-loop world-model runners and analysis.
  - `wmt_icwm_replay.py` runs C10g with a world model in place of the simulator copies.
  - `icwm_an2.py` computes R and the sign tests.
- `fitdiag/`: chain scripts for the world-model experiments since 2026-11-30 (scaling, points, contact, in-context v3 / v4,
  shape check) and small analysis helpers.
- `dash/index.html`: source of the lab dashboard (https://claude.ai/artifact/SLYfzDh75p5P6w46HPZ4JK).
- `map/v2/`: Safety Filter Map builder (https://claude.ai/artifact/WPeCvHbRyYEV5u1fdXN8pm).
  - Add an entry to `updates.json` and run `build_v2.py`.
  - Publish `index.html` with `map_data.json`.
  - Images live in the scratchpad backup under `map/v2/img`.
- Top-level `*_chain.sh` and the task folders (`shelf/`, `tote/`, `tilt/`, `yaw/`, `combo/`, ...): chains behind the stress-test
  and earlier world-model rows of FINDINGS.
