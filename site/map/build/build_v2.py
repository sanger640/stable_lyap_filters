"""Safety Filter Map v2 data: merge the enriched nodes (out_*.json), task pages (tasks.json), the media catalog and branch metadata
into map_data.json. New results later: append to updates.json (same node schema; an entry with an existing id replaces it).
usage: python3 build_v2.py [YYYY-MM-DD]"""
import datetime
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
BRANCHES = [
    ("detect", "Detect", "Deciding that a move might cause irreversible damage: fork monitors, uncertainty, irreversible fragility, failure labels.",
     r"\text{fragile}(a)\iff \exists\, i\le 8:\ F\big(s^{(i)}_{\text{end}}\big)\setminus F(s)\neq\emptyset",
     "F(s) is the set of failure events (topple, off the table, picked object tipped) present in state s; a move a is irreversibly fragile if at least one of 8 noisy imagined futures ends with a failure event that was not there at the start."),
    ("imagine", "Imagine", "Predicting what happens next: noisy simulator copies, and the learned world models meant to replace them.",
     r"s^{(i)}_{t+1}=f\big(s^{(i)}_t,\,a^{(i)}_t+e^{(i)}_t\big),\quad s^{(i)}_0=s,\quad i=1,\dots,8",
     "Each of 8 copies starts from the current state s; a^(i)_t is the flagged move, then the policy's own continuation computed from a fresh perception draw of copy i, e^(i)_t its execution noise, and f a physics simulator (or a learned world model)."),
    ("judge", "Judge", "Scoring safety: the critic learned from play, barrier rules, gates, and the baselines they were compared with.",
     r"\text{pass if } Q(s,a_\pi)>0.9\,V(s),\qquad V(s)=Q(s,\mu(s))",
     "The critic Q, trained once on task-free play with a margin of -1 when a noisy copy shows a new failure and +1 otherwise, flags a move when its score falls below 0.9 of the state's value; flagged moves go to imagination."),
    ("act", "Act", "How a flagged move is changed: gradient edits, sampling, the trust region, and what happens to the gripper. No fallback controller.",
     r"a'=a_\pi+\delta,\ \ \|\delta\|\le D,\ \ \text{accept if } k(a')<k(a)",
     "The edit offsets the policy's move a_pi by delta inside a trust region of radius D and keeps a step only if fewer of the 8 copies go wrong (k); the radius grows after good steps and shrinks after poor ones."),
    ("repr", "Representation", "What the filter sees: privileged state today, latent state from vision and touch as the goal, and robustness to wrong physics.", None, None),
    ("tasks", "Tasks", "Where it was tested: Jenga, pick-and-place, clutter, scanned objects, shelf and tote, wrist and tilt stress tests, outside benchmarks.", None, None),
    ("outputs", "Outputs", "Papers, figures, videos and the tools that produced them.", None, None),
]
SHORT = {"detect": r"\exists\, i\le 8:\ F\big(s^{(i)}_{\text{end}}\big)", "imagine": r"s^{(i)}_{t+1}=f\big(s^{(i)}_t,a^{(i)}_t+e^{(i)}_t\big)",
         "judge": r"Q(s,a_\pi)>0.9\,V(s)", "act": r"a'=a_\pi+\delta,\ \|\delta\|\le D"}
INTRO = ("A generic safety filter for robot manipulation: it watches any policy, and when a move might topple a neighbour or knock "
         "something off the table it imagines the move in eight noisy copies of the scene and edits it until no copy goes wrong. "
         "The critic that decides when to imagine is trained once on task-free play in simulation and used zero-shot with unseen "
         "policies, layouts and objects. This map holds everything tried since September, by the part of the filter it is about.")


def main():
    old = json.loads((H / "base_map_data.json").read_text())       # the first map (groups, branch of old nodes)
    groups = {b["key"]: b["groups"] for b in old["branches"]}
    nodes = []
    for f in sorted(H.glob("out_*.json")):
        nodes += json.loads(f.read_text())
    up = H / "updates.json"
    if up.exists():
        U = {u["id"]: u for u in json.loads(up.read_text())}
        nodes = [U.pop(n["id"], n) for n in nodes] + list(U.values())
    oldn = {n["id"]: n for n in old["nodes"]}
    for n in nodes:                                       # branch / group from the old map unless set
        o = oldn.get(n["id"], {})
        n.setdefault("branch", o.get("branch")); n.setdefault("group", o.get("group"))
    media = json.loads((H / "media_catalog.json").read_text())
    keys = {m["key"] for m in media}
    tasks = json.loads((H / "tasks.json").read_text()) if (H / "tasks.json").exists() else []
    bad = []
    for n in nodes:
        n["media"] = [k for k in n.get("media", []) if k in keys or bad.append((n["id"], k))]
        n["related"] = [r for r in n.get("related", []) if r in oldn or any(r == x["id"] for x in nodes)]
    br = []
    for k, l, b, eq, note in BRANCHES:
        g = [x for x in groups.get(k, []) if any(n["branch"] == k and n["group"] == x for n in nodes)]
        g += sorted({n["group"] for n in nodes if n["branch"] == k} - set(g))
        br.append(dict(key=k, label=l, blurb=b, groups=g, **({"eq": eq, "eq_note": note, "eq_short": SHORT[k]} if eq else {})))
    d = dict(updated=sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat(), intro=INTRO,
             first=min(n["date"] for n in nodes), branches=br, nodes=nodes, tasks=tasks, media=media)
    (H / "map_data.json").write_text(json.dumps(d, ensure_ascii=False, indent=0))
    from collections import Counter
    print("nodes", len(nodes), Counter(n["status"] for n in nodes), "tasks", len(tasks), "media", len(media), "dropped media refs", bad[:10])


main()
