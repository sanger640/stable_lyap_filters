# Brief: enrich the Safety Filter Map pages

The Safety Filter Map is a private research map of everything tried on one project: a generic safety filter for robot
manipulation that stops a policy from causing irreversible damage (toppling neighbours, knocking things off a table), learned
from task-free play in simulation, used zero-shot with unseen policies. Each node = one experiment / decision. The user said the
pages "have so little info ... it makes them useless". Your job: rewrite the nodes you are given into rich, accurate, readable
pages. You write DATA (JSON), not HTML.

## Sources (the only places facts may come from)
- /home/corey/wksp/stable_lyap_filters/docs/FINDINGS.md  — sourced ledger of results (newest first per section). Large: use grep.
- /home/corey/wksp/stable_lyap_filters/results/pnp/pnp_protocol.json — pre-registrations and results (state_filter_v2 holds the recent work).
  Other protocol files: results/jenga/*protocol*.json, results/**/protocol*.json (grep for keys).
- /home/corey/wksp/stable_lyap_filters/paper/rss2027/main.tex — the RSS paper draft (method, equations, tables).
- /home/corey/wksp/stable_lyap_filters/paper/submissions/physwm_camera_ready/main.tex — workshop paper on branching world models.
- git log (git -C /home/corey/wksp/stable_lyap_filters log --oneline) for dates.
Each input node has a "source" field (e.g. "FINDINGS L128: <title words>" or "protocol: <key>"). Line numbers have shifted; search
by the title words. Read the full entry before writing.

## Output
Write a JSON array to the output path in your task, one object per input node (same ids, same order), schema:
{
 "id": "<keep>",
 "title": "<= 60 chars, plain words, says what was tried",
 "status": "worked|partial|failed|running|next|info",   // verify against the sources; fix stale ones (e.g. 'running'/'next' items that have since finished or were dropped). worked = met its bar / became the method; partial = mixed; failed = missed its bar or did not beat the reference; info = a measurement or decision
 "date": "YYYY-MM-DD",                                    // keep unless the source shows another date
 "summary": "one sentence <= 170 chars: the result in plain words, for the card",
 "question": "2-3 sentences: what problem this addressed and why it was worth trying (context a newcomer needs)",
 "setup": ["3-6 short bullet strings: exactly what was done: data, scenes, how many episodes / seeds, what was compared to what, the pass bar if registered"],
 "result": "2-4 sentences with the key numbers exactly as in the source",
 "learned": "1-3 sentences: what it means, the mechanism (why it worked or failed), what it led to next",
 "numbers": [{"label": "short label", "value": "exact value, e.g. 268 → 32 / 1000"}],   // up to 4, only the decisive ones
 "media": ["<media key>", ...],                           // 0-3 keys from media_catalog.json that GENUINELY show this experiment or its exact task; no loose matches; most nodes will have none or a task image
 "eq": "<LaTeX, display math, no $ delimiters>",          // ONLY when the node is about a rule / loss / condition / model that has a defining formula in the sources (e.g. the pass rule Q(s,a) > 0.9 V(s), a CBF condition, a margin definition, a loss). Omit otherwise. Copy notation from the paper where it exists.
 "eq_note": "one sentence defining every symbol in eq",   // required if eq present
 "task": "<task key>",                                    // which task / environment it ran on, from the list below
 "related": ["<id>", ...],                                // 0-4 ids from all_ids.json: the direct predecessor / successor experiments
 "source": "<keep or correct>"
}
Task keys: jenga (Jenga tower: pull a middle block without toppling), knockdown, pour, pnp_ae (pick-and-place layouts A-E),
clutter (clutter layouts t0-t4), heldout (generated held-out layouts), jars (scanned jars and bottles), shelf (shelf restocking),
tote (tote-to-tote), wrist (wrist-rotation stress test), tilt (tilt-while-carrying), combo (turn + tilt on a timer), play (the
task-free generic play data the critic trains on), gso (world-model training scenes from scanned objects), external (outside
benchmarks: SafeLIBERO, SafeManip, ToolHang etc.), edge (block-at-the-table-edge tasks), none.

## Writing rules (strict)
- Only facts in the sources. Never invent numbers, dates or mechanisms. If something is not in the sources, leave it out (shorter is fine).
- Plain language for a smart reader new to the project. NO internal codes in title/summary/question/setup/result/learned/numbers
  (no C10g, C100g, lfc000, PNP5, JQD1, wm_v2, A2, H3, etc.). Use descriptions: C10g = "the headline filter (critic trained on 10
  play layouts, imagination gate, trust-region edits)"; lfc000 = "the Jenga latent CBF filter"; "the critic", "the world model",
  "imagined copies" (8 noisy simulator copies of the scene). Define a term once in a few words if needed.
- Always write "irreversible fragility" in full (never "fragility" alone). Never write "label-free" (say "without failure labels").
- No personal names, emails or affiliations (cite papers by title if needed).
- No em-dashes. Arrows (→) are fine for before → after numbers.
- Keep "worked" / "failed" honest: a failed bar is failed even if it taught something.
- media_catalog.json is at the same folder as this brief. Video captions there describe exactly what each video shows.
