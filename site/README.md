# Safety filter lab site

A static copy of the lab pages, readable by any agent or browser without a claude.ai login.

- `index.html`: the dashboard (headline results, world-model status, running jobs, plan / timeline). Media in `figs/`, `videos/`.
- `map/index.html`: the Safety Filter Map, one page per tried idea and result.
- **`map/map_data.json`: the machine-readable version.** Agents should read this.
  - `nodes`: every experiment, with `title`, `status`, `date`, `question`, `setup`, `result`, `learned`, `numbers` and
    `source`, the protocol key and files.
  - `tasks`: the task ladder.
  - `branches`: the research branches.
- `map/media` links to this folder (`figs/`, `videos/`, `img/`).

**View locally:** `cd site && python3 -m http.server 8000`, then open http://localhost:8000 and http://localhost:8000/map/.
The map needs a server because it fetches its json.

**Update after a result:**
1. Add an entry to `map/build/updates.json` and run `python3 map/build/build_v2.py`. It writes `map_data.json` in its own
   folder; move it to `map/`.
2. Edit `index.html` (the dashboard).
3. Republish both claude.ai pages:
   - dashboard https://claude.ai/artifact/SLYfzDh75p5P6w46HPZ4JK;
   - map https://claude.ai/artifact/WPeCvHbRyYEV5u1fdXN8pm.

The full result list with sources stays in `docs/FINDINGS.md`. The site is the readable summary.
