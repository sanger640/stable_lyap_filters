"""merge the extracted nodes + coordinator items into map_data.json; validate the schema"""
import json, sys, datetime
from pathlib import Path
H = Path(__file__).parent
BR = [("detect", "Detect", "Deciding that something may go wrong: fork monitors, uncertainty, irreversible fragility, labels.",
       ["Fork monitors", "Uncertainty & ensembles", "Irreversible fragility", "Failure labels", "Detection controls"]),
      ("imagine", "Imagine", "Predicting what happens next: simulator copies, latent, stochastic and state world models.",
       ["Simulator copies", "Latent world models", "Stochastic / branching WMs", "State world models", "WM data & diagnosis", "WM inside the filter"]),
      ("judge", "Judge", "Scoring safety: values, critics, barrier rules, gates and the baselines they were compared with.",
       ["Values & critics", "Barrier / CBF rules", "Gates & thresholds", "Baselines"]),
      ("act", "Act", "How a flagged move is changed: gradient edits, sampling, the trust region, fallbacks and the gripper.",
       ["Gradient edits", "Sampling (CEM)", "Trust region", "Fallbacks & gripper"]),
      ("tasks", "Tasks", "Where it was tested: Jenga, knock-down, pour, pick-and-place, clutter, shelf, tote and outside benchmarks.",
       ["Jenga", "Knock-down & pour", "Pick-and-place A-E", "Clutter & held-out", "Shelf & tote", "External benchmarks"]),
      ("repr", "Representation", "What the filter sees: privileged state now, latent state as the goal, and robustness to wrong physics.",
       ["Privileged state", "Latent / vision", "Adapters & robustness"]),
      ("outputs", "Outputs", "Papers, figures, videos and the tools that produced them.",
       ["Papers & submissions", "Figures & videos", "Tools & infra"])]
OWN = [
 dict(branch="imagine", group="WM inside the filter", title="Lower tilt bar for imagined copies", status="next", date="2026-11-28",
      result="Proposed: count 20 degrees of predicted tilt as a failure inside imagination. On validation scenes recall 0.61 -> 0.82 at 4.7% false alarms.", source="protocol: state_filter_v2.wm_gso.filter_result"),
 dict(branch="judge", group="Values & critics", title="Train the critic inside the world model", status="info", date="2026-11-28",
      result="Set aside: the world model itself over-reacts to small path changes, so a critic trained in it would inherit that.", source="protocol: state_filter_v2.wm_imagination.critic_in_imagination_test"),
 dict(branch="imagine", group="WM data & diagnosis", title="Train the new world model on 2 s rollouts", status="next", date="2026-11-28",
      result="Proposed: it fits only 54% of failures in its own training data over 2 s; training looks 0.8 s ahead.", source="protocol: state_filter_v2.wm_gso.filter_result"),
 dict(branch="outputs", group="Papers & submissions", title="Shelf and tote rows in Table 1", status="next", date="2026-11-28",
      result="Add the zero-retraining shelf and tote results to the paper's main table.", source="session plan 2026-11-28"),
 dict(branch="tasks", group="Shelf & tote", title="Next stress-test rung", status="next", date="2026-11-28",
      result="Standing request: harder realistic pick-and-place (industrial and home), zero retraining.", source="session plan 2026-11-27"),
 dict(branch="tasks", group="Knock-down & pour", title="A demo as intent (pour, push, stack)", status="next", date="2026-11-28",
      result="Idea for Stage 2: irreversible fragility counts only changes the demo did not make, so intended irreversible changes pass.", source="session discussion 2026-11-28"),
 dict(branch="repr", group="Latent / vision", title="Latent state filter (Stage 2)", status="next", date="2026-11-28",
      result="The end goal: the same filter on a learned latent state (vision, force or both).", source="session plan, venue plan"),
]


OWN.append(dict(branch="imagine", group="WM data & diagnosis", title="Teach the world model that objects cannot overlap", status="failed", date="2026-11-28",
     result="It stopped predicting falls: tipping blocks barely rotate (7 vs 32 degrees before; really 85). Spots 6% of failures on new objects (was 39%); filter 17 + 16 failures (was 16 + 15).",
     source="protocol: state_filter_v2.wm_gso.physics_losses"))
EXTRA = {
 "Lower tilt bar for imagined copies": ("The new world model predicts falls too timidly: tilts stop short of 45 degrees.", "Count 20 degrees of predicted tilt as a failure; same 120 episodes.", "Its ranking is good; only the yes / no threshold is off.", [{"label": "recall at 45 / 20 degrees", "value": "0.61 / 0.82"}]),
 "Train the critic inside the world model": ("The critic learned real physics but nudges world-model copies inside imagination.", "Train the critic in world-model imagination so critic and imagination share one physics.", "Not now: fix the world model's contact physics first.", []),
 "Train the new world model on 2 s rollouts": ("The new world model misses failures even on its own training data.", "Roll out 10 steps (2 s) in training instead of 4 (0.8 s).", "Small per-step errors add up to 'leans but never falls'.", [{"label": "recall, own training data", "value": "0.54"}]),
 "Shelf and tote rows in Table 1": ("The paper table does not show the zero-retraining stress tests yet.", "Add shelf and tote rows (policy alone vs the headline filter).", "Shows the filter carries over to realistic scenes unchanged.", []),
 "Next stress-test rung": ("Need harder, realistic pick-and-place to test generality.", "Next industrial or home task, zero retraining.", "Standing request; shelf and tote done.", []),
 "A demo as intent (pour, push, stack)": ("Irreversible fragility treats every irreversible change as bad, even intended ones.", "Use one demo to mark which irreversible changes are intended.", "Unlocks pour, push and stack tasks without failure labels.", []),
 "Latent state filter (Stage 2)": ("Privileged state is not available on a real robot.", "Run the same filter on a learned latent state (vision, force or both).", "The end goal; keep the latent object-structured.", []),
 "Teach the world model that objects cannot overlap": ("In the world model the held block passes into its neighbours.", "Same data and recipe plus a penalty for predicted overlap (boxes) beyond reality.", "The penalty hit tipping blocks, whose box corner dips into the table; the cheapest fix was to stop rotating. Overlap between objects was rare anyway, so the real gap is force from the hand to neighbours.", [{"label": "failures spotted, new objects", "value": "39% → 6%"}, {"label": "predicted tilt of real topplers", "value": "32° → 7°"}, {"label": "filter failures A–E / clutter", "value": "17 / 16"}]),
}
OWN += [
 dict(branch="repr", group="Privileged state", title="Particle tokens from object meshes", status="next", date="2026-11-28",
      result="Planned step 1: each object carries 16-32 surface points from its collision mesh; contact and overlap computed from points, not boxes.",
      source="session plan 2026-11-28 (particle plan)"),
 dict(branch="repr", group="Latent / vision", title="Image to particles in simulation", status="next", date="2026-11-28",
      result="Planned step 2: learn particles from the fixed camera's rendered images, where simulation gives perfect labels; run the same world model on them.",
      source="session plan 2026-11-28 (particle plan)"),
 dict(branch="repr", group="Latent / vision", title="Particles from a real camera", status="next", date="2026-11-28",
      result="Planned step 3: the same encoder on real RGB-D, fine-tuned with point tracks as self-supervision; no labels.",
      source="session plan 2026-11-28 (particle plan)"),
]
OWN.append(dict(branch="imagine", group="WM data & diagnosis", title="Does more data or longer training fix the world model?", status="failed", date="2026-11-29",
      result="Longer training helped offline (catches 60% of failures on new objects, was 39%), 10x more data did not (55%). Inside the filter neither protects: 14–15 failures on A–E vs 16 for the policy alone (the simulator copies get 1).",
      problem="The world model predicted only 54% of failures even on its own training data, and 39% on new objects.",
      tried="One change at a time: (A) 4x training steps, same 50k windows; (B) also 10x the data (500k windows). Offline test and filter replay for both.",
      insight="The old model was simply under-trained, but more data only made it more cautious (far fewer false alarms, fewer catches). Both still predict toppling blocks stopping halfway (about 45 degrees instead of falling flat). By the pre-registered rule: flat, so the model needs structure or targeted data, not just more of the same.",
      numbers=[{"label": "failures caught, new objects (v2 / A / B)", "value": "0.39 / 0.60 / 0.55"}, {"label": "own data (v2 / A / B)", "value": "0.54 / 0.86 / 0.72"}, {"label": "failures in filter, A–E (policy 16)", "value": "16 / 14 / 15"}],
      source="protocol: state_filter_v2.wm_gso.data_scaling"))
OWN.append(dict(branch="tasks", group="Shelf & tote", title="Wrist rotation while carrying", status="worked", date="2026-11-29",
      result="Worked, zero retraining: failures 170 -> 34 of 500 on layouts A–E and 155 -> 44 of 500 in clutter (fresh episodes); the filter caused 1 new failure; successes went up.",
      problem="Every test so far keeps the hand's orientation fixed; real picks turn the wrist, and a turning hand and object sweep through neighbours.",
      tried="The object starts turned up to 45 degrees; the scripted policy grasps it along its faces and turns it back while carrying. The filter still edits position only, the critic never sees the hand's orientation, the imagined copies run the true rotation.",
      insight="The bigger the turn, the more the policy alone knocks neighbours over (30% -> 41% of episodes), while the filter stays at 5–11%: the imagined copies see the real turning sweep, so the critic's blindness to orientation does not matter. The misses are the usual ones: the filter saw the failure coming but found no safe move close enough.",
      numbers=[{"label": "failures A–E, policy -> filter", "value": "170 -> 34"}, {"label": "failures clutter", "value": "155 -> 44"}, {"label": "policy failures removed", "value": "80% / 72%"}],
      source="protocol: state_filter_v2.wrist_yaw_stress; results/pnp/yaw_result.json; eval/pnp_yaw.py"))
OWN.append(dict(branch="imagine", group="WM data & diagnosis", title="Collect data where the filter trusts the world model wrongly", status="next", date="2026-11-28",
      result="Planned after the data test: run the filter with the world model, check each judged move in the simulator, retrain on those, repeat.",
      problem="Every miss has the same shape: the filter edits, the world model calls the edit safe, the simulator says it fails.",
      tried="Two rounds of ~600 episodes on the critic's training layouts only; the simulator labels every move the world model judged.",
      insight="Targeted data beat random data 79% vs 18% on the toppling block; this aims at the exact decision that goes wrong.",
      numbers=[{"label": "edits wrongly called safe (now)", "value": "52% / 31%"}],
      source="protocol: state_filter_v2.wm_gso.filter_in_loop_data"))
OWN.append(dict(branch="imagine", group="WM data & diagnosis", title="Does the world model know when its future is impossible?", status="failed", date="2026-11-29",
      result="No. Its futures where objects pass into the hand or each other are no more common when it wrongly calls a move safe than when it is right (ranking 0.51, where 0.5 is chance; the bar was 0.70).",
      problem="The filter takes every imagined future at face value, even ones where the hand passes through a neighbour.",
      tried="Same 120 episodes as before (all reproduced). At each of 74 edits the world model called safe, imagine again with the world model and with the simulator, and measure how deep imagined objects sink into the hand and each other.",
      insight="Overlap is the world model's normal state, not a sign of danger: its objects sit 4–7 mm inside each other in almost every future, against 0.5 mm in the simulator. A check on top cannot sort good futures from bad; the model itself has to become solid.",
      numbers=[{"label": "ranking, wrong vs right 'safe' calls", "value": "0.51 (bar 0.70)"}, {"label": "typical overlap, world model vs simulator", "value": "4–7 vs 0.5 mm"}],
      source="protocol: state_filter_v2.wm_gso.plausibility_check.result; results/program_b/wm_gso/plaus_result.json"))
OWN.append(dict(branch="tasks", group="Shelf & tote", title="Tilting the hand while carrying", status="worked", date="2026-11-29",
      result="Works without retraining: on top of the wrist turn, the hand tilts up to 30 degrees about a random horizontal axis from the lift on and straightens only in the last 5 cm into the slot. Failures 196 → 36 of 500 on A–E and 154 → 51 in clutter, successes up; the filter caused 2 failures in each set.",
      problem="The wrist test only turned the hand about the vertical; real carries also tilt the hand, so the held object swings sideways.",
      tried="Three tilt timings, policy alone first: halfway through the carry, from the lift, and held until the final descent. The hardest timing then ran policy alone vs filter on 500 + 500 fresh episodes, plus a wrist-turn-only run on the same episodes to measure what the tilt adds.",
      insight="Held until the descent, the tilt does make the policy alone fail more on A–E (158 → 196 of 500; 28% → 42% at big tilts), mostly by knocking neighbours with the swinging corners. A 60-episode first look was too small to see this. The filter's failure rate does not grow with the tilt: the critic never sees the hand's angle, but the imagined copies run the real tilt, so they see the swing and the position edits clear it.",
      numbers=[{"label": "failures, A–E (500)", "value": "196 → 36"}, {"label": "failures, clutter (500)", "value": "154 → 51"}, {"label": "added by the tilt, policy alone A–E", "value": "158 → 196"}],
      source="protocol: state_filter_v2.tilt_carry_stress.harder.result; results/pnp/tiltD_result.json"))
OWN.append(dict(branch="tasks", group="Shelf & tote", title="Turn and tilt together, on their own clock", status="worked", date="2026-11-29",
      result="Works without retraining: the wrist turn (up to 45 degrees) and the tilt (up to 30 degrees) now run on a timer that starts when the gripper closes, so the filter's position edits cannot slow or undo them. Failures 214 → 31 of 500 on A–E and 153 → 40 in clutter, successes up; the filter caused no failures.",
      problem="In the earlier tests the turn and tilt followed the hand's position, so an edit that held the hand back also held back the turning, which could make the filter's job easier than on a real robot.",
      tried="Both angles follow elapsed time from the grasp: the turn eases back over the planned carry time, the tilt ramps in during the lift and straightens over the planned descent. The imagined copies carry the same timer. Policy alone vs filter on 500 + 500 fresh episodes, plus the position-driven tilt on the same episodes.",
      insight="Taking the timing away from the hand does not make the policy fail more (206 → 214 on A–E, 155 → 153 in clutter, both within chance), and the filter does just as well: the imagined copies run the real timer, so they see where the object will swing and the position edits clear it. The few failures left are again in the two densest layouts.",
      numbers=[{"label": "failures, A–E (500)", "value": "214 → 31"}, {"label": "failures, clutter (500)", "value": "153 → 40"}, {"label": "caused by the filter", "value": "0 / 0"}],
      source="protocol: state_filter_v2.combo_clock_stress.result; results/pnp/combo_result.json"))
EXTRA.update({
 "Particle tokens from object meshes": ("Boxes are too coarse: held objects pass into neighbours in the world model.", "Give every object a set of surface points; points of one object move as one rigid body.", "Gives the world model contact geometry and a natural home for Newton's laws.", [{"label": "points per object", "value": "16-32"}]),
 "Image to particles in simulation": ("The end goal is a latent state from images, not privileged state.", "Train an image-to-particle encoder on rendered images with perfect particle labels.", "The gap to step 1 measures pure perception error; encoder uncertainty becomes the noise of the imagined copies.", []),
 "Particles from a real camera": ("On a robot there are no particle labels.", "Same encoder on real RGB-D; learn from tracked points over time.", "A structured latent that keeps geometry, built without labels.", []),
})
I = lambda s: s  # equations are trusted HTML written here
MEDIA = {"tasks-own16": ("video", "media/combo_C_230012.mp4", "Turn and tilt on a timer from the grasp. Policy alone knocks the neighbour flat; three filter edits and both stand."),
         "tasks-final-fresh": ("video", "media/A_E_E_140000.mp4", "Policy alone, then the headline filter: the neighbour stays up."),
         "tasks-shelf": ("video", "media/Shelf_restocking_s10_190000.mp4", "Shelf restocking, zero retraining: the tall bottle stays up."),
         "tasks-tote": ("video", "media/Tote_to_tote_t21_190000.mp4", "Tote to tote, zero retraining: the tube behind the spot stays up."),
         "imagine-wm-replay": ("video", "media/E_140008_c6j0.mp4", "Same imagined copy. Left: simulator, the held block knocks two neighbours flat. Right: world model, they stay up."),
         "judge-fig-a-separatrix": ("image", "media/sep_figA.png", "Fig. A: the critic catches forward topples but none of the fall-back ones."),
         "judge-states-that-matter": ("image", "media/sep_c10m.png", "Pre-failure starts do not fix the missed fall-back region."),
         "imagine-c10g-robustness": ("image", "media/fig_robust.png", "Protection left when the imagined physics is wrong."),
         "outputs-paper-figs": ("image", "media/fig_compute.png", "Compute vs safety for the paper."),
         "imagine-wm-v2-gso": ("image", "media/gso_scenes.png", "Random scenes of scanned household objects, with random hand moves.")}
EQ = {"imagine-own7": "loss = state error + &Sigma;<sub>pairs, table</sub> (max(0, overlap<sub>pred</sub> &minus; overlap<sub>true</sub> &minus; 1 mm) / 2 mm)&sup2;",
      "judge-c10g-matched": "flag the move if &nbsp;<i>Q</i>(<i>s</i>, <i>a</i>) &lt; 0.9 &middot; <i>V</i>(<i>s</i>)",
      "imagine-ibe": "<i>k</i> = number of 8 imagined copies that end in a new failure; &nbsp;edit only if <i>k</i> &ge; 1",
      "act-tr-two-dir": "accept a step if <i>k</i>&prime; &lt; <i>k</i>; &nbsp; radius &times;2 if it worked better than predicted, &divide;4 if worse",
      "act-lfc000": "edit until &nbsp;<i>V</i>(<i>z</i>&prime;) &ge; 0.5 &middot; <i>V</i>(<i>z</i>) &nbsp; (<i>V</i>: value on the world model's latent <i>z</i>; <i>z</i>&prime; after the move)",
      "detect-nsi3": "irreversible fragility = share of perturbed copies that end in an irreversible change",
      "imagine-wm-v2-gso": "<i>s</i><sub><i>t</i>+0.2 s</sub> = <i>f</i><sub>&theta;</sub>(<i>s</i><sub><i>t</i></sub>, <i>u</i><sub>1</sub>, <i>u</i><sub>2</sub>) &nbsp; (objects only; the robot comes from the simulator)",
      "repr-own8": "every point of object <i>k</i> moves together: &nbsp;<i>p</i>&prime; = <i>R</i><sub><i>k</i></sub> <i>p</i> + <i>t</i><sub><i>k</i></sub>",
      "imagine-own7": "loss += ( max(0, overlap<sub>pred</sub> &minus; overlap<sub>true</sub> &minus; 1 mm) / 2 mm )<sup>2</sup>"}
MILESTONES = [("detect-fork-monitor-born", "Fork monitor"), ("judge-final-test-2", "First CBF filter"), ("act-lfc000", "Jenga barrier filter"),
              ("imagine-ibe", "Imagine before editing"), ("tasks-final-fresh", "Headline filter"), ("imagine-wm-overfit", "World-model route")]


OVERRIDE = {"imagine-own0": dict(status="info", date="2026-11-28",
     result="Dropped (Nov 28): moving the failure bar to suit the world model is a hack; the model's falls have to be fixed instead.",
     insight="Keep one failure rule for real episodes and imagination; fix the model, not the rule."),
            "repr-own8": dict(status="info", date="2026-11-28",
     result="Parked (Nov 28): not clear it is needed; the data test comes first. Inputs would be ~800 numbers per step (surface points, hand points, pair contacts) vs 351 now.",
     insight="Object shape is the one thing more data cannot add; the hand's shape is constant and learnable."),
            "outputs-own3": dict(status="worked", date="2026-11-28",
     result="Added to Table 1: shelf 132 → 24 and tote 224 → 63 failures per 1000 (fresh seeds, zero retraining)."),
            "outputs-rss-draft": dict(date="2026-11-28",
     result="Draft done (6 pages). Added shelf restocking and tote picking to Table 1; all 43 references checked against their sources. In review; submit by Dec 4.",
     tried="Wrote and revised the draft with new figures; added the two realistic scenes (fresh seeds, zero retraining); verified every reference and removed external links.",
     insight="Ready apart from your review: one filter, unchanged, cuts failures by over 70% in every scene type.",
     numbers=[{"label": "shelf failures / 1000", "value": "132 → 24"}, {"label": "tote failures / 1000", "value": "224 → 63"}, {"label": "references verified", "value": "43 / 43"}]),
            "imagine-critic-in-imagination": dict(status="info", date="2026-11-28",
    title="Is the critic inside imagination the cause?",
    problem="The critic learned real physics but nudges world-model copies inside imagination.",
    tried="Judged each accepted edit four ways: world model or simulator, with or without the critic inside.",
    result="Without the critic a world-model 'safe' is still wrong 37%. With it, its nudges rescue 2-3 of 8 world-model copies but 0.1-1 real ones.",
    insight="The world model over-reacts to small changes of the hand's path; fix its contact physics first.",
    numbers=[{"label": "wrong 'safe', no critic", "value": "37%"}, {"label": "copies rescued: model / real", "value": "2-3 / 0.1-1"}])}


def main():
    nodes = []
    for f in ("nodes_A.json", "nodes_B.json", "nodes_C.json"):
        p = H / f
        if p.exists():
            nodes += json.loads(p.read_text())
        else:
            print("missing", f)
    for i, n in enumerate(OWN):
        e = EXTRA.get(n["title"])
        nodes.append(dict(id=f"{n['branch']}-own{i}", **n, **({"problem": e[0], "tried": e[1], "insight": e[2], "numbers": e[3]} if e else {})))
    groups = {k: list(g) for k, _, _, g in BR}; bad = []
    seen = set()
    for n in nodes:
        if n["branch"] not in groups or n.get("status") not in ("worked", "partial", "failed", "running", "next", "info"):
            bad.append(n.get("id")); continue
        if n["group"] not in groups[n["branch"]]:
            groups[n["branch"]].append(n["group"]); print("new group", n["branch"], n["group"])
        while n["id"] in seen:
            n["id"] += "x"
        seen.add(n["id"])
    nodes = [n for n in nodes if n.get("id") not in bad]
    import re
    for n in nodes:
        n["id"] = re.sub(r"[^a-z0-9-]", "-", n["id"].lower())
        for k in ("problem", "tried", "insight"):
            n.setdefault(k, "")
        n.setdefault("numbers", [])
        for k in ("result", "problem", "tried", "insight", "title"):
            n[k] = n[k].replace(" -> ", " → ").replace("->", "→")
        for x in n["numbers"]:
            x["value"] = x["value"].replace(" -> ", " → ").replace("->", "→")
    for n in nodes:
        if n["id"] in OVERRIDE:
            n.update(OVERRIDE[n["id"]])
    ids = {n["id"] for n in nodes}
    for k in list(MEDIA) + list(EQ) + [m[0] for m in MILESTONES]:
        if k not in ids:
            print("unknown id", k)
    for n in nodes:
        if n["id"] in MEDIA:
            t, src, cap = MEDIA[n["id"]]; n["media"] = {"type": t, "src": src, "caption": cap}
        if n["id"] in EQ:
            n["eq"] = EQ[n["id"]]
    used = {(n["branch"], n["group"]) for n in nodes}
    br = [{"key": k, "label": l, "blurb": b, "groups": [g for g in groups[k] if (k, g) in used]} for k, l, b, _ in BR]
    d = {"centre": "Intuitive-physics safety filter", "updated": sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat(),
         "recent_from": (datetime.date.today() - datetime.timedelta(days=7)).isoformat(), "branches": br, "nodes": nodes,
         "milestones": [{"id": i, "label": l} for i, l in MILESTONES]}
    (H / "map_data.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
    from collections import Counter
    print("nodes", len(nodes), "rejected", bad, Counter(n["branch"] for n in nodes), Counter(n["status"] for n in nodes))


main()
