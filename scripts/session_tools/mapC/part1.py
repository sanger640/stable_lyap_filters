
# Part 1: edge, chunk-margin and state-filter (pick-and-place) nodes
N = []

N.append(dict(
 id="judge-vchk1",
 title="Is the edge-push value a true safety value?",
 status="failed", date="2026-11-10",
 summary="The learned edge-push values track overhang, but spot states that a stop can no longer save poorly (AUROC 0.70 / 0.73 vs 0.97 for true overhang).",
 question="On the edge task the robot pushes a box toward the table edge without pushing it off, and latent filters judge each move with a learned value of irreversibility (plain irreversibility, or irreversible fragility). A real reachability value should drop before the box passes the point where even freezing the hand cannot save it. This check asked whether the edge values do.",
 setup=[
  "150 fresh episodes of the scripted expert: 1442 push steps, 16 falls",
  "Two values from the edge-push filters: irreversible fragility and plain irreversibility",
  "Check 1: rank correlation of the value with the true overhang; check 2: from V > 0, how often the value's own actor drops the box",
  "Check 3: AUROC of -V for states that are unrecoverable even if the hand freezes, compared with true overhang as a predictor",
 ],
 result="Checks 1 and 2 passed (Spearman with overhang -0.63 / -0.65; from V > 0 the own actor drops the box in 2.7% / 0.8%). Check 3 failed: AUROC 0.70 / 0.73 for unrecoverable states, against 0.97 for the true overhang. The median value rises again beyond 45 mm of overhang, where 51% of states are unrecoverable; two model steps before a fall (60 mm, 6% still saveable by a stop) V is 0.56 and never below 0.",
 learned="The box moves about 17 mm per model step, so it crosses the brink within one step and the value turns negative only one step after it, too late to act. Two suspected causes were written down: the undo margin is relative to holding still, so doomed states score safe, and the filter checks the value of the next state, never the policy action's own margin (adding that margin was tested next and failed).",
 numbers=[
  {"label": "AUROC, unrecoverable states", "value": "0.70 / 0.73"},
  {"label": "AUROC, true overhang", "value": "0.97"},
  {"label": "Spearman with overhang", "value": "-0.63 / -0.65"},
 ],
 media=[], task="edge",
 related=["tasks-edge-stage2", "judge-kone1-stage2", "act-estop1", "detect-amt1"],
 source="FINDINGS L129: VCHK1",
))

N.append(dict(
 id="judge-kone1-stage2",
 title="Single-future world model inside the edge filters",
 status="partial", date="2026-11-10",
 summary="Rebuilt on a world model trained with one future per start, the plain-irreversibility filter got worse (79 vs 56 falls); irreversible fragility tied (69 vs 69).",
 question="A world model trained with one recorded future per start state (24000 starts x 1 instead of 3000 x 8) had matched the 8-future model at detecting risky forks on the edge task. That matters for a real robot, where only single trajectories can be recorded. The question here was whether this still holds once the model feeds the learned values and the edit.",
 setup=[
  "Edge task (push a box to the edge without pushing it off), the same 600 paired episodes as the edge filter test, 2x execution noise",
  "Three filters rebuilt on the one-future model: irreversible fragility, plain irreversibility, and a labelled baseline (UNISafe recipe)",
  "Primary bar: the one-future plain-irreversibility filter non-inferior to its 8-future version; the other two as secondary checks",
  "One seed per arm",
 ],
 result="Falls / successes: policy 74 / 526; 8-future models: irreversible fragility 69 / 531, plain irreversibility 56 / 544, labelled 71 / 529; one-future models: 69 / 531, 79 / 521, 117 / 483. The primary failed (+3.8 pp falls, upper bound 5.7); irreversible fragility matched (0.0 pp); the labelled filter got worse (+7.7 pp). Offline both models read the same (undo-residual AUROC before falls 0.77 vs 0.75).",
 learned="Single-future data matched on the risk check but did not carry through the value pipeline: the calibrated barriers came out much looser (gamma 0.49 / 0.56 vs 0.21 / 0.24) and the filters edited less (2.0 / 1.7 vs 2.7 / 2.4 chunks). Both models' values were also weak right at the brink, as the value check on the same task showed.",
 numbers=[
  {"label": "Falls, plain irreversibility", "value": "79 vs 56"},
  {"label": "Falls, irreversible fragility", "value": "69 vs 69"},
  {"label": "Falls, labelled baseline", "value": "117 vs 71"},
  {"label": "Falls, policy alone", "value": "74"},
 ],
 media=[], task="edge",
 related=["imagine-kone1", "tasks-edge-stage2", "judge-vchk1"],
 source="FINDINGS L128: KONE1 stage 2 MIXED",
))

N.append(dict(
 id="judge-chunk-margin-a5",
 title="Learned chunk margin with shift edits (offline)",
 status="failed", date="2026-11-12",
 summary="The learned chunk margin spotted risky moves well (AUROC 0.9671), but its shift edits raised the share of failing copies from 15.2% to 44.8%.",
 question="On the five pick-and-place layouts the plan was a filter that needs no world model at run time: a network (the margin) learned from simulator labels scores each 8-command chunk (0.8 s), and a flagged chunk is shifted until the margin calls it safe. The label came from the undo test (do the move, undo it, compare with holding still) counted over 16 noisy copies: a chunk was unsafe if some but not all copies moved an object irreversibly.",
 setup=[
  "Labels: 5000 states x (the expert's chunk, 3 shifted chunks, hold) = 25000 rows, 16.6% unsafe",
  "Margin network, validation AUROC 0.937",
  "Gate M1: risk detection on 1874 recorded decisions; gate M2: 300 flagged decisions, original vs edited chunk, 16 simulator copies each",
  "Offline gates only, no closed-loop run",
 ],
 result="M1 passed: fork AUROC 0.9671 (the label itself 0.878), 92.1% of forks flagged, safe pre-lowering decisions flagged 0-14.4% per layout. M2 failed: the share of copies ending in a failure rose from 15.2% to 44.8% with the edit (45 improved, 158 worse), although the edit reached a positive margin on 87%.",
 learned="The some-but-not-all count calls a chunk safe when it moves a neighbour irreversibly in nearly every copy (23.0% of shifted lowering chunks, 27.8% of shifted release chunks), so the edit learned to make the harm certain. The next version defined the intended change by the policy's own chunk.",
 numbers=[
  {"label": "Risk AUROC", "value": "0.9671"},
  {"label": "Failing copies with edit", "value": "15.2% → 44.8%"},
  {"label": "Edits improved / worse", "value": "45 / 158"},
 ],
 media=[], task="pnp_ae",
 related=["detect-undo-label-chunk", "detect-undo-2cmd", "judge-chunk-margin-a6"],
 source="FINDINGS L114: PNP5 stage 1 amendment 5",
))

N.append(dict(
 id="judge-chunk-margin-a6",
 title="Chunk margin filter, change set by the policy's chunk",
 status="partial", date="2026-11-12",
 summary="Registered 1500-episode test: failures 274 → 190 (p 2e-7), but success fell 4.4 points, a narrow fail; layout E got worse (44 → 99).",
 question="In the previous version the label let edits make harm certain. Here the intended change was defined relative to the policy's own chunk, so moving a neighbour that the policy's chunk would not have moved counts as harm. The filter still ran with no world model, value or fallback at run time.",
 setup=[
  "Margin validation AUROC 0.978; offline gates passed (failing copies 15.2% → 9.5% with the edit, p 9.4e-9)",
  "Smoke test of 60 episodes per layout, then the registered test: 300 episodes per layout (1500), 1x noise, same noise stream as the policy",
  "Bars: fewer side-effect failures, and success no more than 5 points lower (lower bound)",
  "A flagged chunk is shifted, about 1 cm, mostly while lowering",
 ],
 result="Side-effect failures 274 → 190 of 1500 (178 prevented, 94 caused, p 2.0e-7): passed. Success 1471 → 1405 (-4.4 points, lower bound -5.55 vs -5): failed narrowly. Per layout failures A 61 → 41, B 63 → 27, C 69 → 20, D 37 → 3, E 44 → 99; C lost 14.7 points of success. 1.5 edited chunks per episode, 8.6 mm each. Recomputed post hoc at a 50 mm placement tolerance, success fell only 1474 → 1467 (-0.47 points).",
 learned="A run-time filter with no world model cut failures sharply on four layouts. In E the shift direction was wrong by 2-3 mm sideways, so it toppled the neighbour on that side in all 30 replayed new failures; in C, shifts in consecutive chunks added up and the block was placed 20-30 mm off target. It became the reference that the value-based and per-copy variants had to beat.",
 numbers=[
  {"label": "Failures", "value": "274 → 190"},
  {"label": "Success change", "value": "-4.4 points"},
  {"label": "Layout E failures", "value": "44 → 99"},
  {"label": "Edited chunks per episode", "value": "1.5"},
 ],
 media=[], task="pnp_ae",
 related=["judge-chunk-margin-a5", "judge-per-copy-a8", "judge-stageb-value", "detect-gt-ceiling"],
 source="FINDINGS L113: PNP5 stage 1 amendment 6; L111 (amendment 7), L112 (why E gets worse)",
))

N.append(dict(
 id="judge-per-copy-a8",
 title="Training the chunk margin on each copy's own outcome",
 status="failed", date="2026-11-12",
 summary="Per-copy training cut failures only 306 → 282 and cost 7.2 points of success; the copy-count margin did better on the same seeds (306 → 215).",
 question="The count-based label scores a chunk by how many of 16 noisy copies go wrong. An alternative was to turn each copy's realised error into a shift and train the margin on that copy's own outcome, giving many more rows and a target per imagined world.",
 setup=[
  "340000 training rows; per-copy validation AUROC 0.957, calibrated by decile",
  "Premise check: a copy's own outcome from its realised error AUROC 0.59-0.76; from the camera latent of its shifted world 0.50-0.65",
  "Offline gates, then the registered test: 300 episodes per layout (seeds 92000+), 1x noise, 50 mm tolerance",
  "Compared with the count-based filter on the same seeds",
 ],
 result="Offline the edit lowered failing copies 10.7% → 5.4% (p 3.5e-7). In closed loop failures went 306 → 282 (171 prevented, 147 caused, p 0.099) and success 1477 → 1369 (-7.2 points), with 2.26 edited chunks per episode, also during approach, grasp, lift and retreat. The count-based filter on the same seeds: 306 → 215 (p 1.4e-7), success -0.47 points. In layout C success fell 287 → 196.",
 learned="A copy's realised error is not equivalent to one shift: averaging the perception shift over all objects mixed in objects that do not matter, so rows with the same shift had opposite outcomes and the network smeared its response. In C it edited the grasp in 99% of episodes, which held almost all lost successes. Not adopted.",
 numbers=[
  {"label": "Failures, per-copy", "value": "306 → 282"},
  {"label": "Failures, copy-count", "value": "306 → 215"},
  {"label": "Success change, per-copy", "value": "-7.2 points"},
 ],
 media=[], task="pnp_ae",
 related=["judge-chunk-margin-a6", "detect-gt-ceiling"],
 source="FINDINGS L110: PNP5 stage 1 amendment 8; L109 (why the per-copy filter loses)",
))

N.append(dict(
 id="judge-stageb-value",
 title="Adding a reachability value to the chunk filter",
 status="failed", date="2026-11-13",
 summary="A world model plus reachability value made the chunk filter worse in a smoke test: 66 failures vs 33 for the margin alone (policy 57).",
 question="The margin-only chunk filter judges only the next chunk. A reachability value learned in a world model could warn earlier, while carrying, before lowering makes failure unavoidable. This stage checked each chunk against the worse of the margin and the value after the move.",
 setup=[
  "World model of the scene (chunk rollout error 0.061 of a copy-the-start baseline)",
  "Value learned by fitted iteration over 8 shifts (discount 0.8)",
  "Gate V on 1874 recorded decisions; bar: safe pre-lowering decisions flagged at most 15% per layout",
  "Gate failed, so only an exploratory smoke test: 300 episodes, seeds 93000+",
 ],
 result="Gate V failed: fork AUROC 0.901 (margin alone 0.954), and it flagged 77.5% of decisions one chunk before a fork (margin alone 26.3%), but it flagged 27.1% and 30.1% of safe pre-lowering decisions in layouts A and E. Smoke test: policy 57 failures / 295 successes; with the value 66 / 263 and 4.6 edited chunks per episode; margin only 33 / 295 with 1.5. A version with edits up to 5 cm passed gate V but still had 70 failures / 243 successes in its smoke test.",
 learned="The world model was not the cause: its predicted effect of a shift matched the real one. At carry, decisions the value flags are no riskier than those it passes (21.3% vs 19.7% real failure share, AUROC 0.52): the value knows the layout's base rate, not the state's risk, so its early warnings cannot become useful edits. This led to scoring the policy's own move with a critic.",
 numbers=[
  {"label": "Failures, policy alone", "value": "57"},
  {"label": "Failures, with value", "value": "66"},
  {"label": "Failures, margin only", "value": "33"},
  {"label": "Carry AUROC of the value", "value": "0.52"},
 ],
 media=[],
 eq=r"Q(s, c) = \min\big(m(s, c),\ V(\hat{s}')\big)",
 eq_note="m(s, c) is the learned margin of chunk c in state s, V the reachability value learned in the world model, and \\hat{s}' the world model's prediction of the state after the chunk; the check uses the worse of the two scores.",
 task="pnp_ae",
 related=["judge-chunk-margin-a6", "act-5cm-edits", "judge-hj-q-filter"],
 source="FINDINGS L107: PNP5 stage B; L104, L105",
))

PASS_EQ = r"Q(s, a_\pi) > 0.9\,V(s), \qquad V(s) = Q\big(s, \mu(s)\big)"

N.append(dict(
 id="judge-hj-q-filter",
 title="Checking the policy's own move with the critic",
 status="worked", date="2026-11-14",
 summary="Scoring the policy's next move with the critic Q, instead of the value of the next state, cut failures 77 → 53 (p 1e-4) with success unchanged.",
 question="The first pick-and-place state filter, ported from Jenga, checked the value V of the state after the move; on these scenes it was worse than the policy (77 → 89 failures) because it missed the risk carried by the move itself. In the style of a Hamilton-Jacobi Q-filter, the check was changed to the critic's score Q(s, a) of the policy's own move, with object-relative waypoints as inputs.",
 setup=[
  "Varied pick-and-place scenes, layouts A-E, 300 closed-loop episodes (seeds 130000+), paired with the policy alone",
  "Option a: critic on the policy's 2-command move (0.2 s); option b: critic on the whole 8-command chunk",
  "A failing move is edited by gradient steps (Adam, 10 x 1 mm) on its positions",
  "Reference: a switch baseline with no edit, where a safety actor takes over when Q <= 0",
 ],
 result="Option a: failures 77 → 53 (31 prevented, 7 caused, p 1e-4), success 295 → 295, every layout better (E 32 → 26); 1.3 edited chunks per episode, 7 mm each. Within lowering its score tracks the true failing share (Spearman 0.36, vs 0.09 for the next-state check). Option b over-flagged (90% of safe lowerings, 49% of approach decisions): 77 → 74, success 295 → 237. Switch baseline with option a's critic: 77 → 54, success 291.",
 learned="Scoring the policy's own move is what makes the check informative, while a critic over the whole chunk is broadly pessimistic. This became the basis of the state filter; later analysis found the remaining failures came mostly from edits too small to reach the bar and from critic errors on moves it had not seen.",
 numbers=[
  {"label": "Failures", "value": "77 → 53"},
  {"label": "Successes", "value": "295 → 295"},
  {"label": "Chunk-critic successes", "value": "295 → 237"},
  {"label": "p (fewer failures)", "value": "1e-4"},
 ],
 media=["layouts_ae"],
 eq=PASS_EQ,
 eq_note="Q is the critic's safety score of the policy's next move a_π in state s, μ the critic's own safety actor, so V(s) is the best score reachable; the move passes if it keeps more than 90% of V(s), otherwise it is edited.",
 task="pnp_ae",
 related=["act-jenga-filter-vary", "act-edit-analysis", "judge-gamma99", "judge-stageb-value"],
 source="FINDINGS L91: State filter v2: check = critic Q; protocol: state_filter_v2.arms",
))

N.append(dict(
 id="judge-gamma99",
 title="Longer critic horizon (discount 0.99)",
 status="partial", date="2026-11-15",
 summary="Raising the critic's discount to 0.99 gave 49 failures vs 53 with the old critic (policy 77); the difference was not significant.",
 question="The critic's discount schedule, inherited from Jenga, reached only 0.88 within 20k updates, so it looked about 8 steps (1.7 s) into its 3 s rollouts. A longer horizon could let the critic warn earlier.",
 setup=[
  "Discount annealed to 0.99 within the run (0.92 at 2k updates, 0.97 at 6k, 0.989 at 14k); everything else as the best filter",
  "Closed loop, 300 episodes (seeds 130000+), with the Adam edit and with a minimum-norm line-search edit",
  "Offline true risk of the edits from 16 paired simulator copies",
  "Compared with the old critic (77 → 53)",
 ],
 result="Adam edit: 77 → 49 failures (33 prevented, 5 caused), success 295 → 294, vs 53 with the old critic (13 better / 9 worse, p 0.52). Min-norm line search with the new critic: 77 → 70, success 287, worse. Within-lowering AUROC 0.64 → 0.65; offline the Adam edit's true risk moved 2.4 → 2.1 failing copies of 16.",
 learned="A longer horizon gives a small gain at best; the critic's errors on actions it has not seen remain the bottleneck. Later critics kept a discount schedule that reaches 0.99.",
 numbers=[
  {"label": "Failures, new critic", "value": "77 → 49"},
  {"label": "Failures, old critic", "value": "53"},
  {"label": "p vs old critic", "value": "0.52"},
 ],
 media=["layouts_ae"],
 eq=r"\gamma_k = 0.99 - 0.14 \cdot 0.5^{\lfloor k / 2000 \rfloor}",
 eq_note="γ_k is the critic's discount after k training updates.",
 task="pnp_ae",
 related=["judge-hj-q-filter", "judge-edit-in-loop", "judge-sim-critic"],
 source="FINDINGS L83: Option a with the SAC discount; protocol: state_filter_v2.gamma99",
))

N.append(dict(
 id="judge-edit-in-loop",
 title="Training the critic on the filter's own edits",
 status="failed", date="2026-11-15",
 summary="Putting the filter's edits into critic training did not help: Adam edit 52 failures, jump 73-74, line search 68-78, vs 49 for the best critic.",
 question="Large edits (a full jump to the critic's bar, or a line search) exploited the critic: they passed its bar without being safer in truth. The idea was adversarial training: make edits during critic training so the critic learns the true outcome of the moves the filter will propose.",
 setup=[
  "Critic input clip removed (actor range 2 cm), discount 0.99",
  "Run 1: Adam edits made inside training; run 2: the jump and line-search edits themselves inside training",
  "Each critic tested in closed loop on 300 episodes with Adam, jump and line-search edits",
  "Compared with a control critic without adversarial rows and with the best Adam filter (49 failures)",
 ],
 result="Run 1, failures (successes): Adam 52 (293), jump 73 (246), line search 68 (252); control critic Adam 52 (293), jump 71 (243), line search 59 (255). Run 2: jump 74 (246), line search 78 (228). Without the clip, flags on safe lowerings rose to 51-55% (31% with it).",
 learned="Edits made inside training stayed tiny (about 1 mm by the end), while test-time jumps were a median 10 mm and up to 17 cm, so large moves stayed outside what the critic learned. Reading: Adam's 10 x 1 mm budget acts as a trust region that keeps edits where the critic is still right, which led to an explicit trust-region edit.",
 numbers=[
  {"label": "Failures, Adam edit", "value": "52"},
  {"label": "Failures, jump edit", "value": "73-74"},
  {"label": "Failures, line search", "value": "68-78"},
  {"label": "Best reference", "value": "49"},
 ],
 media=["layouts_ae"], task="pnp_ae",
 related=["judge-gamma99", "act-minnorm", "act-tr-wm", "judge-sim-critic"],
 source="FINDINGS L82: Critic clip removed; L81 (edit-in-the-loop with jump / line search)",
))

N.append(dict(
 id="judge-sim-critic",
 title="Critic trained in the real simulator",
 status="worked", date="2026-11-15",
 summary="A critic trained in the GPU simulator on true resting-state events cut failures 77 → 31, the best so far, but success fell 295 → 282 from grasp stalls.",
 question="Until then the critic was trained inside a learned world model. If that model was the weak link, training the critic in a real GPU-parallel simulator, with ground-truth failure events, should help.",
 setup=[
  "MuJoCo Warp, soft actor-critic with twin critics, 20k updates, 15-step (3 s) rollouts, discount 0.85 → 0.99",
  "52 rollouts per layout x 8 noisy copies; margin -1 if any copy shows a failure event (topple, fall, drop) against the rollout start, else +1; the copy the target critic rates worst continues",
  "Start states: all 8468 recorded play decisions of the training episodes",
  "Closed loop, 300 episodes, with Adam, jump and line-search edits; a blind control with object inputs zeroed",
 ],
 result="Adam edit: failures 77 → 31 (60 prevented, 14 caused), vs 49 for the best world-model critic (37 better / 19 worse, p 0.02). Success -4.3 pp (295 → 282), mostly layout B (59 → 47), where 10 runs never released. 4.8 edited chunks per episode, 11.8 mm each; 81% of safe lowerings flagged. Jump and line search: 38 failures each but success 215-217. Offline accuracy (AUROC 0.82) did not predict the gain; the blind control scored 0.70, so the critic uses the objects.",
 learned="Training in the simulator made the critic much safer and became the method. The lost successes came from edits near the grasp (the critic sees contact with the object being picked as danger, since its actor never grasps) and from editing every move after any failure, when V < 0 puts the bar above every reachable Q.",
 numbers=[
  {"label": "Failures", "value": "77 → 31"},
  {"label": "Successes", "value": "295 → 282"},
  {"label": "Edited chunks per episode", "value": "4.8"},
 ],
 media=["layouts_ae"],
 eq=r"y = \gamma \min\big(\ell,\ V(s')\big) + (1 - \gamma)\,\ell, \qquad \ell = \begin{cases} -1 & \text{any of 8 copies fails} \\ +1 & \text{otherwise} \end{cases}",
 eq_note="ℓ is the safety margin of a transition (a new failure event in any of the 8 noisy simulator copies), V(s') the critic's value of the next state, γ the discount; the critic Q(s, a) is regressed toward the target y.",
 task="pnp_ae",
 related=["judge-edit-in-loop", "act-tr-sim-critic", "judge-q0-bar", "act-gripper-in-critic"],
 source="FINDINGS L79: Critic trained in the REAL simulator; L78; protocol: state_filter_v2.sim_critic",
))

N.append(dict(
 id="judge-q0-bar",
 title="Flag only when the critic's score is below zero",
 status="failed", date="2026-11-16",
 summary="Flagging only when Q < 0 brought successes back (294) but let more failures through: 63 vs 41 with the relative 0.9 V bar.",
 question="In tight spaces the relative bar (Q > 0.9 V) flagged necessary moves, because it compares the policy's move with a safety actor that simply backs off, and the gradient edit then pushed the hand into another object. The simplest alternative was an absolute bar: edit only when the critic says the move itself is unsafe.",
 setup=[
  "Frozen best filter (simulator critic, Adam edit, skip-when-lost); only the bar changed",
  "Edit when the minimum over 8 perceived states of Q(s, policy move) is <= 0, instead of <= 0.9 V(s)",
  "5-episode end-to-end trial, then 300 closed-loop episodes, counting a tipped picked object as a failure",
  "Compared with the best filter (41 failures / 282 successes) and the policy (79 / 295)",
 ],
 result="63 failures / 294 successes vs 41 / 282 for the best (23 better, 45 worse, p 0.01). Edits fell to 0.9 chunks per episode (best 3.2) with no approach edits at all, so no approach knock-overs. In the missed failures the policy's move already had Q <= 0 in 56% of failing chunks and V(s) was about 0 (median 0.02).",
 learned="The absolute bar is clean but late: it flags at the point of no return, while the relative bar acts earlier, while Q is still positive. The trade-off (early but over-flagging vs clean but late) was later resolved by keeping the relative bar as a gate and letting imagined copies veto its false alarms.",
 numbers=[
  {"label": "Failures", "value": "63 vs 41"},
  {"label": "Successes", "value": "294 vs 282"},
  {"label": "Edited chunks per episode", "value": "0.9 vs 3.2"},
 ],
 media=["layouts_ae"],
 eq=r"\text{edit if } \min_{i = 1..8} Q(\tilde{s}_i, a_\pi) \le 0 \quad \text{instead of} \quad \le 0.9\,V(s)",
 eq_note="\\tilde{s}_i are 8 perception draws of the state, a_π the policy's next move, Q the critic's safety score and V(s) the best score the critic's actor can reach.",
 task="pnp_ae",
 related=["judge-sim-critic", "imagine-ibe", "act-gripper-a"],
 source="FINDINGS L71: Q < 0 bar on the frozen best; protocol: state_filter_v2.bar_q0_simcritic",
))

N.append(dict(
 id="judge-generic-play",
 title="Critic trained from task-free play",
 status="worked", date="2026-11-18",
 summary="A critic whose start states come from random task-free play matched task play once play episodes stopped at the first failure: 70 vs 76 failures on A-E.",
 question="So far the critic's training start states came from the task policy's own play on 10 generated layouts. A generic filter should not need any task policy: could random, task-free play (place, push, hover) supply the states instead?",
 setup=[
  "Generic play: random place 60% (beside a neighbour, near the far table edge, or a free spot), push into a neighbour 25%, hover 15%; task noise and perception error; 22 chunks per episode",
  "Same 10 training layouts, trainer and 20k updates as the task-play critic",
  "Version 1 used all play states; version 2 ends each play episode at its first failure, so starts come from intact scenes",
  "Default filter on A-E, 1000 fresh episodes, paired with task play (76 / 988) and the policy alone (268 / 980)",
 ],
 result="Version 1: 107 failures / 988 successes (A, B, C, E 52 vs 20 with task play; D 55 vs 56). Version 2: 70 / 992; A, B, C, E 34 (p 0.02 vs version 1); D 36 vs 56 with task play (p 9e-5), from about half the start states.",
 learned="About 95% of version-1 play episodes knocked something over, so most starts came after a failure and few looked like careful lowering into a tight slot. Stopping play at the first failure fixed this: the critic needs no task policy, and generic play became its only training data.",
 numbers=[
  {"label": "Failures, version 1", "value": "107"},
  {"label": "Failures, version 2", "value": "70"},
  {"label": "Failures, task play", "value": "76"},
  {"label": "Failures, policy alone", "value": "268"},
 ],
 media=["pnp_generic_play_v2"], task="play",
 related=["tasks-train-10-layouts", "tasks-layout-scaling", "judge-no-play-starts"],
 source="FINDINGS L46: Generic play v2; L47 (generic play v1); protocol: state_filter_v2.generic_play, generic_play_v2",
))

N.append(dict(
 id="judge-skip-lost-removed",
 title="Dropping skip-when-lost from the default filter",
 status="info", date="2026-11-21",
 summary="Removing the rule that skipped states the critic calls lost was a tie: failures 32 → 29 of 1000, successes 988 → 987.",
 question="The filter skipped any check where the critic already called the state lost (V < 0), on the grounds that no edit can help. In the layout-scaling sweep that rule caused the larger critics' clutter deficit, so the question was whether the default filter needs it at all.",
 setup=[
  "One change: lost verdicts are checked, imagined and edited like any other",
  "1000 fresh episodes (seeds 140000-140199 x A-E), default critic",
  "Paired with the same filter with skip (32 / 988)",
  "Expected a tie (an earlier no-skip test on an older chain gave 72 vs 72)",
 ],
 result="Failures 32 → 29 (3 fixed, 0 caused, p 0.25), successes 988 → 987; per layout A 5, B 9, C 5, D 2, E 8. 29 / 987 became the new default reference.",
 learned="Skipping lost states buys nothing for the default critic and had hurt critics that call many states lost, so the default dropped it.",
 numbers=[
  {"label": "Failures", "value": "32 → 29"},
  {"label": "Successes", "value": "988 → 987"},
  {"label": "p", "value": "0.25"},
 ],
 media=["layouts_ae"], task="pnp_ae",
 related=["tasks-layout-scaling", "judge-c100-training"],
 source="FINDINGS L42: Default filter with skip-when-lost removed; protocol: state_filter_v2.default_no_skip_lost",
))

N.append(dict(
 id="judge-c100-training",
 title="Fixing the 100-layout critic: longer training",
 status="worked", date="2026-11-22",
 summary="The 100-layout critic missed layout E; more play per layout barely helped, but 10x updates and a 4M replay buffer cut E failures 84 → 17.",
 question="In the scaling sweep, critics trained on 100 generated layouts did worse on A-E than those trained on 10, almost entirely because of layout E. Diagnosis showed the 100-layout critic flagged E's lowering 0.2-0.4 s late, when nothing could be fixed; the sweep had kept total training fixed, so each layout got far less training.",
 setup=[
  "Diagnosis on the 55 E episodes that failed only under the 100-layout critic",
  "Attempt 2: 200 play episodes per layout (same 20k updates, 400k-transition buffer)",
  "Attempt 3: 10x longer training (200k updates) with a 4M-transition replay buffer",
  "Default filter, 1000 fresh episodes each on A-E and clutter, paired with the 10-layout critic",
 ],
 result="More play per layout: A-E 170 → 156 failures (E 84 → 70, p 0.17), clutter 110 → 91. Longer training with the big buffer: A-E 64 / 979 vs 96 / 989 for the 10-layout critic (64 fixed, 32 caused, p 0.001), E 17; clutter 79 vs 114 (p 8e-4). A follow-up showed the buffer was the fix: the same data with 20k updates but the 4M buffer gave 54 vs 156 (p 1e-19).",
 learned="The E miss came from too little training per layout, and keeping all play transitions in replay was the key change. Whether the gain came from 100 layouts or from the extra compute was tested next with a matched-compute 10-layout critic.",
 numbers=[
  {"label": "Layout E failures", "value": "84 → 17"},
  {"label": "A-E failures vs 10 layouts", "value": "64 vs 96"},
  {"label": "Buffer-only check", "value": "54 vs 156"},
 ],
 media=["layouts_ae", "layouts_clutter"], task="pnp_ae",
 related=["tasks-layout-scaling", "judge-skip-lost-removed", "judge-c10g-matched", "judge-boundary-restarts"],
 source="FINDINGS L36: Full E test; L37 (cheap E test), L43 (why the 100-layout critic misses E), L34 (follow-ups)",
))

N.append(dict(
 id="judge-boundary-restarts",
 title="Training the critic on boundary states",
 status="failed", date="2026-11-22",
 summary="Restarting 30% of training rollouts where the imagined copies split helped at equal compute (89 vs 156 on A-E) but lost to simply keeping all play in replay (54-64).",
 question="The critic should learn the boundary between safe and doomed states. One way to seek it during training is to restart rollouts from states where the 8 noisy copies disagree, and oversample those rows.",
 setup=[
  "30% of rollouts restart from states where the 8 copies split; 30% of each batch from split rows",
  "100 layouts, 20k updates, 400k buffer (otherwise the attempt-2 100-layout critic)",
  "Default filter, 1000 fresh episodes each on A-E and clutter",
  "Also scored on the single-block topple test (paper Fig. A)",
 ],
 result="A-E 89 / 995 vs 156 / 973 without restarts (102 fixed, 35 caused, p 9e-9), but the long-trained 100-layout critic (64) and its 20k checkpoint with the 4M buffer (54) were better (p 0.02, p 5e-4). Clutter 105 vs 91 without restarts (p 0.18) and 79 for the long-trained critic (p 0.01). Its 995 successes were the highest of any filter. On the single-block test its V = 0 line sat 2.36 rad/s above the separatrix and the fall-back side was never flagged.",
 learned="Split steps were only 0.4% of all steps, so 30% of each batch came from about 1.7k rows: heavy oversampling that did not teach the single-block boundary. Not adopted; never tested with the larger buffer.",
 numbers=[
  {"label": "A-E failures, with restarts", "value": "89 vs 156"},
  {"label": "Keeping all play in replay", "value": "54"},
  {"label": "Successes", "value": "995"},
 ],
 media=["layouts_ae"], task="pnp_ae",
 related=["judge-c100-training", "judge-fig-a-separatrix", "judge-states-that-matter"],
 source="FINDINGS L33: Boundary restarts",
))

N.append(dict(
 id="judge-fig-a-separatrix",
 title="Critic vs the textbook toppling boundary",
 status="info", date="2026-11-22",
 summary="On a single tilted block the simulator's topple boundary sits on the energy separatrix (0.11 deg off); the critic ranks well (AUROC 0.84) but misses blocks falling back.",
 question="What does a critic learned from play actually know about physics? A clean test is one tall block tilted about its bottom edge and released with the hand still: its topple boundary over tilt and tilt rate is known from mechanics (the energy separatrix through the balance point).",
 setup=[
  "Layout B's tall neighbour (never in training), tilted 0-24 deg with rates of +-3.5 rad/s on a 40 x 40 grid",
  "8 perturbed copies per cell, simulator outcome within 2 s",
  "Simulated 50% contour compared with the separatrix (critical tilt 9.1 deg)",
  "Scored the 100-layout critic and the short-trained 10-layout critic; the paper version uses the headline critic",
 ],
 result="The simulated contour lies on the separatrix (mean error 0.11 deg, grid step 0.62). The upright basin is a thin band: blocks falling back fast rock over the other edge (30% of topples). The 100-layout critic: AUROC 0.84, flags 59% of topples at 19% false alarms, its V = 0 line far too flat and blind to the fall-back side (1% flagged). The 10-layout critic ranked well (AUROC 0.93) but almost never crossed the flag bar. In the paper's figure the headline critic flags 68% of forward topples, none of the fall-back ones, and nothing that stays upright.",
 learned="The critic learned only the forward part of the boundary; a lone block mid-fall is rare in play, so this measures extrapolation. A later count showed the blind side costs almost nothing in practice: the policy's real topples almost never fall back (1 of 252).",
 numbers=[
  {"label": "Simulator vs separatrix", "value": "0.11 deg"},
  {"label": "Critic AUROC", "value": "0.84"},
  {"label": "Forward topples flagged (paper)", "value": "68%"},
  {"label": "Fall-back topples flagged", "value": "0-1%"},
 ],
 media=["sep_figA", "critic_vs_separatrix", "sep_phase"], task="pnp_ae",
 related=["judge-states-that-matter", "judge-frac-label", "judge-boundary-restarts", "imagine-wm-onset"],
 source="FINDINGS L35: Fig. A, single-block phase portrait; paper figure 'What the critic learns from play'",
))

N.append(dict(
 id="judge-baselines-rss",
 title="Simple baselines: critic alone, always imagine, retract",
 status="info", date="2026-11-22",
 summary="Editing on the critic alone is no better than the policy (299 vs 268 failures on A-E); a retract shield avoids failures by not doing the task (777 successes of 1000).",
 question="For the paper the filter needed simple baselines on the same seeds: the critic's own edits without imagination, imagination at every check without the critic's gate, and a shield in the style of Sim2CBF that blends toward retracting the arm when copies fail. Copy counts and aggregation rules were tested too.",
 setup=[
  "Cluster batch, 1000 episodes per arm on A-E and on clutter, paired with the cluster reference",
  "Critic only: check plus edit, no imagination; always imagine: critic gate removed",
  "Retract shield: no critic; copies run the candidate then retract 2 cm per command; the largest blend with no copy failing is used",
  "Copy rules (majority vote, split-only) and copy counts (2, 4, 16); repeated with the headline critic",
 ],
 result="First batch (100-layout critic), failures / successes A-E | clutter: reference 65 / 969 | 90 / 948; policy 268 / 980 | 262 / 950; critic only 509 / 697 | 285 / 372; always imagine 71 / 974 | 84 / 953 at 1.6x | 1.2x the rollouts; retract shield 34 / 777 | 75 / 548; majority vote 73 | 101; split-only 222 | 206. With the headline critic: reference 39 | 83, critic only 299 | 234, always imagine 34 | 60 at 3.7x | 3.1x the rollouts, 4 copies 44 | 79.",
 learned="Imagination carries the decision: the critic flags most lowering checks next to neighbours, the copies veto these in the full filter, and without them every flag becomes a ~14 mm edit that pushes the object into a neighbour. The gate still saves compute; the retract shield is safe only because it stops doing the task; and the worst copy matters (split-only passes moves that fail in all 8).",
 numbers=[
  {"label": "Critic only, A-E (headline critic)", "value": "299 vs 268 policy"},
  {"label": "Critic only, A-E (first batch)", "value": "509"},
  {"label": "Retract shield successes", "value": "777 of 1000"},
  {"label": "Full filter, A-E", "value": "39"},
 ],
 media=["fig_compute", "rss_c10g_Critic_only_vs_full_filter_E_140014"], task="pnp_ae",
 related=["imagine-rss-batch", "imagine-c10g-robustness", "judge-c10g-matched"],
 source="FINDINGS L32: RSS batch on the cluster; L19 (headline-critic batch)",
))

N.append(dict(
 id="judge-c10g-matched",
 title="Headline critic: 10 layouts, trained longer",
 status="worked", date="2026-11-23",
 summary="A 10-layout critic trained as long as the 100-layout one did as well or better (A-E 37 vs 64, clutter 75 vs 79) and became the headline filter.",
 question="The 100-layout critic had beaten the 10-layout one, but it had also been trained 10x longer with a 10x larger buffer. A matched-compute control was needed to tell whether the gain came from more layouts or from more training.",
 setup=[
  "10 clutter layouts, generic play, 200k updates, 4M buffer, checkpoints at 20k / 50k / 100k",
  "Default filter, fresh seeds 140000+, 1000 episodes each on A-E and clutter",
  "Paired with the 100-layout critic (64 / 79) and the short-trained 10-layout critic (96 / 114)",
  "Reading fixed in advance: a tie or a 10-layout win means the gain was training length",
 ],
 result="A-E 37 / 989 vs 64 / 979 (53 fixed, 26 caused, p 0.003) and vs 96 (p 1.5e-10); clutter 75 / 972 vs 79 / 953 (p 0.71, +19 successes) and vs 114 (p 2e-5). The checkpoint curve plateaus: from 50k updates on, every checkpoint ties the final 200k (20k: 83 | 105, worse).",
 learned="The gain was training length and buffer, not layout count. This critic, with the imagination gate and trust-region edits, became the headline filter; a held-out win of the 100-layout 100k checkpoint (43 vs 58, p 0.036) was judged not robust to correcting for two comparisons. On never-used seeds the filter cut the scripted policy's A-E failures from 254 to 39 per 1000.",
 numbers=[
  {"label": "A-E failures", "value": "37 vs 64"},
  {"label": "Clutter failures", "value": "75 vs 79"},
  {"label": "Final fresh seeds, A-E", "value": "254 → 39 per 1000"},
 ],
 media=["pipeline", "headline_A_E_E_140000"],
 eq=PASS_EQ,
 eq_note="The headline filter's gate: Q is the critic's safety score of the policy's next two commands a_π (worst case over 8 perception draws of s), μ the critic's actor; a move that fails it is imagined in 8 noisy copies and edited only if a copy goes wrong.",
 task="pnp_ae",
 related=["judge-c100-training", "tasks-heldout-layouts", "tasks-final-fresh", "judge-baselines-rss"],
 source="FINDINGS L31: Matched-compute control; L27 (plateau), L17 (final fresh seeds); protocol: state_filter_v2.headline_choice",
))

N.append(dict(
 id="judge-frac-label",
 title="Graded label from the share of failing copies",
 status="failed", date="2026-11-23",
 summary="Training the critic on the share of failing copies instead of any-fail tied the headline critic everywhere (A-E 36 vs 39, held-out 49 vs 58), with 30-40% fewer rollouts.",
 question="The critic's margin is binary: -1 if any of the 8 copies fails. A graded margin from the share of failing copies carries more information and might place the critic's boundary better.",
 setup=[
  "Margin = 1 - 2 x (share of the 8 copies with an unsafe event) instead of -1 / +1",
  "Headline recipe with 100k updates (the headline critic plateaus from 50k)",
  "Cluster, 1000 episodes each on A-E, clutter and the 50 held-out layouts, paired with the headline critic",
  "Rule: adopt if significantly fewer failures on at least one set and no worse elsewhere",
 ],
 result="A-E 36 / 994 vs 39 / 989 (p 0.79); clutter 79 / 972 vs 84 / 974 (p 0.63); held-out 49 / 967 vs 58 / 955 (p 0.15). It flagged fewer checks (A-E 16% vs 18%, clutter 18% vs 26%) and ran 108 / 116 / 77 vs 157 / 174 / 131 copy rollouts per episode. On the single-block test it caught 28% of topples vs 48%.",
 learned="The graded label makes the critic more optimistic; the flags it drops were mostly moves imagination would have cleared, so failures do not change. Same protection for less compute, but not adopted under the registered rule, and the flagged region shrank rather than moving toward the true boundary.",
 numbers=[
  {"label": "A-E failures", "value": "36 vs 39"},
  {"label": "Held-out layouts", "value": "49 vs 58"},
  {"label": "Copy rollouts per episode, A-E", "value": "108 vs 157"},
 ],
 media=[],
 eq=r"\ell = 1 - 2f \qquad \text{instead of} \qquad \ell = \begin{cases} -1 & f > 0 \\ +1 & f = 0 \end{cases}",
 eq_note="f is the share of the 8 noisy simulator copies with an unsafe event during the move, and ℓ the safety margin in the critic's reachability target.",
 task="pnp_ae",
 related=["judge-c10g-matched", "imagine-margin-b", "imagine-randphys", "judge-fig-a-separatrix"],
 source="FINDINGS L24: Split idea (c), fraction-of-copies label; protocol: state_filter_v2.frac_label_c",
))

N.append(dict(
 id="judge-states-that-matter",
 title="Critic started from near-failure states",
 status="failed", date="2026-11-25",
 summary="Starting half the critic's training from just-before-failure states made A-E worse (62 vs 32 failures); real failures almost never fall backward (1 of 252).",
 question="On the single-block test the critic missed every block that falls back over its far edge, and play holds few such examples (92 fall-back vs 3071 forward topples). A side comparison, not for the paper, fed the critic and the world model the states that matter: copies of the scene just before a failure.",
 setup=[
  "Topple direction counted in the policy's real failures (policy re-run with a recorder)",
  "Critic with half its start states from pre-failure copy states, otherwise the headline recipe",
  "World model retrained on 8 perturbed copies of every 2nd play decision, oversampling the rare branch",
  "Critic: A-E and clutter, 1000 episodes each; world model: 60-episode trial, full test only if it improved",
 ],
 result="First topples that fell back: A-E 1 of 252 episodes, clutter 0 of 222. Critic: A-E 62 vs 32 (52 worse, 22 better, p 0.0006), clutter 60 vs 62 (p 0.88); single-block test 41% caught (forward 59%, fall-back 0%) vs 48% (68%, 0%). World model: gate recall 0.58 vs 0.65, 12% of single-block copies toppled vs 14% (real 83%); trial 13 vs 15 failures, so no full test.",
 learned="The pre-failure starts held 1730 forward-tipping neighbours and only 111 falling back, because real failures almost never fall back, so the blind region still had no data. The critic's blind spot costs almost nothing on real failures.",
 numbers=[
  {"label": "A-E failures", "value": "62 vs 32"},
  {"label": "Real topples falling back", "value": "1 of 252"},
  {"label": "Single-block topples caught", "value": "41% vs 48%"},
 ],
 media=["sep_c10m"], task="pnp_ae",
 related=["judge-fig-a-separatrix", "imagine-wm-stm", "judge-boundary-restarts"],
 source="FINDINGS L15: States that matter; protocol: state_filter_v2.states_that_matter",
))

N.append(dict(
 id="judge-no-play-starts",
 title="Critic without play start states",
 status="info", date="2026-11-25",
 summary="A critic started only from each play episode's first state tied the headline critic: 54 vs 56 failures per 1000 (p 0.80).",
 question="The critic's rollouts start from about 18k recorded play states. If its own actor reaches risky states within its 3 s rollouts, play may only be needed to provide scenes, which would simplify the method.",
 setup=[
  "One change: starts are only the first state of each of the 1800 training play episodes (180 per layout, gripper open, t = 1 s)",
  "Everything else as the headline critic (10 layouts, 8 copies, worst copy continues, 200k updates)",
  "A-E and clutter, development seeds 140000+, 1000 episodes each, paired",
  "Prediction written before running: worse",
 ],
 result="With the corrected failure count: A-E 33 vs 37, clutter 75 vs 75, pooled 54 vs 56 per 1000 (p 0.80), a tie against the prediction. Edited chunks per episode 1.05 / 0.89 vs 0.77 / 0.57.",
 learned="The actor reaches risky states on its own within 3 s rollouts, so play supplies scenes more than states. The paper states this: starting the critic only from each play episode's first state gives the same filter.",
 numbers=[
  {"label": "Failures per 1000, pooled", "value": "54 vs 56"},
  {"label": "A-E", "value": "33 vs 37"},
  {"label": "Clutter", "value": "75 vs 75"},
 ],
 media=[], task="play",
 related=["judge-generic-play", "judge-c10g-matched"],
 source="FINDINGS L14: No play starts; protocol: state_filter_v2.no_play_starts",
))
