
# Part 2: Jenga latent values, barrier rules, gates and baselines (Oct 25 - Nov 6)
N = []

JENGA = "On the Jenga-style task (a diffusion policy pulls the middle red block from three upright blocks without toppling its neighbours), "

CBF_EQ = r"\min_{j = 1..8} V(z'_j) \ \ge\ (1 - \gamma)\, V(z)"
CBF_NOTE = "z is the current latent state of the image world model, z'_j the imagined next latents for 8 noisy draws of the policy's command, V the learned value, and γ the barrier rate (γ = 0.1 means a move must keep 90% of the current value); a failing move is edited by gradient through the world model and value."

N.append(dict(
 id="judge-lf2",
 title="Value trained without failure labels: offline gate",
 status="worked", date="2026-10-25",
 summary="A value trained without failure labels, on a margin from the fork statistic, passed its gate (AUROC 0.885 vs 0.829 labelled) but ran low on 24% of decisions.",
 question=JENGA + "the published latent safety filter learns a reachability value from labelled topples. The aim was the same value without failure labels: replace the topple classifier with a margin network learned from the fork statistic (how much imagined futures spread when the robot holds still), then train the value with the same recipe.",
 setup=[
  "Margin network learned from the fork statistic (passed its own gate: AUC 0.875 for topples 1-3 chunks ahead)",
  "Value trained by soft actor-critic with the strong labelled baseline's recipe, 60k updates, in the DINOv2 latent world model",
  "Gate: safety actor not saturated, value after the actor's plan above holding still, AUROC vs toppling futures",
  "Topple labels used only for grading",
 ],
 result="Gate passed: actor saturated 0.2%; imagined value after 4 model steps, median 0.968 (actor) vs 0.870 (hold) vs 0.864 (policy); AUROC of -V vs any toppling future 0.885 (labelled value 0.829). But 24% of held-out decisions had V < 0.3, and a smoke test at threshold 0.30 overrode the policy on 17-29% of model steps.",
 learned="Without labels the value ranks danger better, but its scale is lower on real states, so thresholds tuned for the labelled value over-trigger; a threshold of 0.00 was added before any development episode. As a switch to the safety actor it traded the task for topples; as a barrier edit it gave the Jenga latent CBF filter (development topples 27 → 2).",
 numbers=[
  {"label": "AUROC", "value": "0.885"},
  {"label": "Labelled value AUROC", "value": "0.829"},
  {"label": "Decisions with V < 0.3", "value": "24%"},
 ],
 media=[], task="jenga",
 related=["detect-lf1", "judge-state-alarm", "act-lf3-switch", "act-lfc000"],
 source="FINDINGS L298: lflsf LF2 offline gate",
))

N.append(dict(
 id="judge-state-alarm",
 title="Value without labels as a state alarm",
 status="info", date="2026-10-25",
 summary="As an alarm, the value trained without failure labels flags 51% of pre-topple states at 10% false alarms, vs 44% for the labelled value.",
 question="Before using the new value in a filter, a grading-only check asked whether it is a better alarm than the labelled value. Their scales differ, so they were compared at the same false-alarm rate.",
 setup=[
  "Held-out recorded Jenga episodes; topple labels used only for grading",
  "Thresholds set so both values alarm on 5 / 10 / 20% of safe states",
  "Recall measured on states 1-3 chunks before a topple",
 ],
 result="At 5 / 10 / 20% safe alarms it flagged 31 / 51 / 76% of pre-topple states vs 23 / 44 / 68% for the labelled value; AUC 0.868 vs 0.845. It was low on 30% of safe states with the gripper closed.",
 learned="It is the better alarm, but on a different scale, so the switch sweep added rate-matched thresholds (-0.25, -0.15) chosen without labels.",
 numbers=[
  {"label": "Recall at 10% alarms", "value": "51% vs 44%"},
  {"label": "AUC", "value": "0.868 vs 0.845"},
 ],
 media=[], task="jenga",
 related=["judge-lf2", "act-lf3-switch"],
 source="FINDINGS L299: the value is a better state alarm than the labelled one",
))

N.append(dict(
 id="judge-lf5",
 title="Value on an 8x-scaled fork margin",
 status="failed", date="2026-10-25",
 summary="A value on the fork margin at 8x the noise scale passed its gate but was low on 44% of decisions; its best edit let 12 topples through vs 2 for the selected edit.",
 question="The first switch arms showed the 4x-scale margin marked the grasp itself as fragile: with the bottom tenth of states as the failure set it flagged 18% of safe gripper-closed states. At 8x scale that dropped to 9% while pre-topple states stayed flagged, so a value on the 8x margin might stop blocking the grasp.",
 setup=[
  "Margin from the spread of 30-step hold futures at 8x the errors, otherwise as the 4x margin",
  "Value trained exactly as before, value gate first",
  "Development sweep, 100 episodes, 2x noise: switch arms at rate-matched thresholds and the latent CBF edit",
  "Selection by the development rule over all switch and edit arms so far",
 ],
 result="The value passed its gate but was below 0.3 on 44% of held-out decisions (4x value 24%). Topples / successes / strict successes / time-outs: policy 27 / 64 / 58 / 2; switch arms 20 / 43 / 36 / 32 and 15 / 42 / 39 / 40; CBF edit 12 / 57 / 48 / 29. The selection stayed the latent CBF edit on the 4x value (2 / 64 / 57 / 21).",
 learned="A larger noise scale made the value more pessimistic rather than more precise. A diagnosis found the root: the fork margin is not a failure set at all, because a fallen scene is calm and scores safe.",
 numbers=[
  {"label": "Decisions with V < 0.3", "value": "44%"},
  {"label": "Best edit topples", "value": "12"},
  {"label": "Selected edit topples", "value": "2"},
 ],
 media=[], task="jenga",
 related=["act-lfc000", "judge-lf6", "detect-switch-overtrigger"],
 source="FINDINGS L287: lflsf LF5 (pre-registered dev sweep); results/jenga/lflsf_LF5_protocol.json",
))

N.append(dict(
 id="judge-lf6",
 title="Side-effect value in closed loop",
 status="failed", date="2026-10-25",
 summary="A value on a side-effect margin (scene changed away from the robot) matched the labelled filter (9 topples) but not the selected latent CBF edit (2).",
 question="The fork margin scored post-topple scenes as safe, so it is not a proper failure set. A side-effect margin is one: the latent change of the scene since the first view (98th percentile over image patches), thresholded without labels on pre-grasp states. It is absorbing, as a reachability failure set must be, in the spirit of relative-reachability side-effect penalties.",
 setup=[
  "Side-effect margin learned from a single frame (held-out Spearman 0.967, post-topple vs safe AUC 0.988)",
  "Value trained with the same recipe; gate passed (AUROC 0.797, V < 0.3 on 15% of decisions)",
  "Development sweep, 100 episodes, 2x noise: three switch thresholds and the latent CBF edit",
  "Compared with the labelled filter on the same episodes and with the selected edit",
 ],
 result="Topples / successes / strict successes / time-outs: policy 27 / 64 / 58 / 2; switch arms 16 / 66 / 52 / 11, 11 / 60 / 38 / 19, 7 / 41 / 27 / 42; CBF edit 9 / 75 / 59 / 11 (31.5 edits of 10.5 mm per episode). Labelled filter: 9 / 76 / 59. The selection over all values stayed the latent CBF edit on the fork-margin value (2 / 64 / 57 / 21).",
 learned="A principled failure set gave a filter as good as the labelled one without labels, but not better than the selected edit. The next step was a value whose failure set is irreversibility measured by the undo test.",
 numbers=[
  {"label": "Edit topples / successes", "value": "9 / 75"},
  {"label": "Labelled filter", "value": "9 / 76"},
  {"label": "Selected edit topples", "value": "2"},
 ],
 media=[], task="jenga",
 related=["detect-lf6a", "act-lfc000", "judge-lf5", "judge-irrm-a1"],
 source="FINDINGS L285: lflsf LF6 (pre-registered dev sweep); results/jenga/lflsf_LF6_protocol.json",
))

N.append(dict(
 id="judge-irrm-a1",
 title="Value built on irreversibility (undo test)",
 status="worked", date="2026-10-25",
 summary="A value whose failure set is irreversibility (0.8 s undo test) passed its gate: AUC 0.809, below 0 on 0.6% of safe grasps vs 18.8% for the hold-still margin value.",
 question="The hold-still fork margin value treated the grasp itself as dangerous. Irreversibility is a better notion of failure: the undo test runs the move, reverses it, and compares the scene with holding still; a lasting difference means something changed for good. Could a value built on it rank danger without calling safe states failures?",
 setup=[
  "Margin network from the 0.8 s undo test, worst case over 64 draws at 2x noise; 59,690 labels, 5.6% of sampled actions irreversible",
  "Value trained with the strong labelled baseline's recipe (margin = min of irreversibility margin and uncertainty), 60k updates, 4.5 h",
  "Offline gate on 4679 fresh decisions: AUC pre-topple vs safe, share of safe grasping and approach states with V < 0",
  "Pre-registered",
 ],
 result="Margin: held-out Spearman 0.639, AUC vs the true flag 0.981, 1.6% of reversible actions below 0. Value: actor saturated 0.03%, V after actor 0.96 vs hold 0.92, AUROC 0.864; on fresh decisions AUC 0.809, V < 0 on 0.6% of safe grasping and 0.2% of safe approach states (hold-still fork margin value: 0.826 / 18.8% / 7.4%).",
 learned="It ranks danger without false failures, but it rarely crosses 0 (2.5% of pre-topple decisions; 5th percentile 0.40), so a level test would almost never fire and the barrier's relative condition has to do the work. This value at the 90% barrier became the confirmed Jenga latent CBF filter.",
 numbers=[
  {"label": "Decisions AUC", "value": "0.809"},
  {"label": "V < 0 on safe grasps", "value": "0.6%"},
  {"label": "Hold-still fork margin value", "value": "18.8%"},
  {"label": "V < 0 before topples", "value": "2.5%"},
 ],
 media=[], task="jenga",
 related=["detect-irrm1", "detect-cf3", "judge-irrm-b", "judge-irrm-a2"],
 source="FINDINGS L268: IRRM amendment 1, arm A",
))

N.append(dict(
 id="judge-irrm-b",
 title="Hold-still fork margin value trained at real noise",
 status="failed", date="2026-10-25",
 summary="Retrained at real (1x) noise, the hold-still fork margin value was still below 0 on 19.0% of safe grasps; in the filter successes fell to 71 vs 85 for the policy.",
 question="The always-on latent CBF edit with the hold-still fork margin value cost successes at real noise. One explanation was that the value had been trained at twice the measured noise and was therefore over-cautious. This arm retrained it at 1x to test that.",
 setup=[
  "Value retrained at 1x noise, same recipe (passed the value gate, AUROC 0.888)",
  "Fresh decisions: share of safe grasping moves with V < 0",
  "Always-on latent CBF edit at 1x, 100 development episodes, imagined noise matched",
  "Bar: no cost vs the policy at real noise",
 ],
 result="Below 0 on 19.0% of safe grasping moves (2x value 18.8%), AUC 0.824. Closed loop at 1x, topples / successes / strict / time-outs / red-block falls: 0 / 71 / 63 / 14 / 15 with 42.5 edits per episode; with the 2x value 0 / 76 / 63 / 14 / 10; policy 5 / 85 / 76 / 5 / 5. The no-cost bar failed (successes 25 lost vs 11 gained, p 0.029; red-block falls p 0.041).",
 learned="The over-caution comes from the hold-still fork margin's failure set itself, which marks a fixed share of ordinary states as failure, not from the training noise. That pointed to an irreversibility-based failure set.",
 numbers=[
  {"label": "V < 0 on safe grasps", "value": "19.0%"},
  {"label": "Successes vs policy (1x)", "value": "71 vs 85"},
  {"label": "Edits per episode", "value": "42.5"},
 ],
 media=[], task="jenga",
 related=["judge-irrm-a1", "detect-interference", "imagine-n1m"],
 source="FINDINGS L270: IRRM amendment 1, arm B",
))

N.append(dict(
 id="judge-irrm-a2",
 title="Irreversibility value in the always-on edit",
 status="partial", date="2026-10-25",
 summary="With the irreversibility value the always-on edit cost nothing at real noise (89 vs 85 successes) but prevented only 8 of 27 topples at 2x noise.",
 question="The irreversibility value does not call grasps failures. In the always-on latent CBF edit, would it remove the interference (lost successes, stalls) seen with the hold-still fork margin value, and still prevent topples?",
 setup=[
  "Always-on latent CBF edit (barrier V' >= 0.5 V) with the irreversibility value",
  "Variant that also adds the action's own irreversibility to the check",
  "100 development episodes at 1x (imagined noise matched) and at 2x",
  "Bar at 1x: no cost vs the policy",
 ],
 result="1x, topples / successes: policy 5 / 85; irreversibility value 1 / 89 with 0.9 edits per episode, never losing a policy success (0 lost, 4 gained): passed; with the action term 3 / 84 and 21.1 edits: failed. 2x: policy 27 / 64; irreversibility value 19 / 73 (topples 10 vs 2 discordant, p 0.039; successes +9, p 0.022); with the action term 22 / 42 and 30 time-outs; hold-still fork margin edit 2 / 64 with 21 time-outs.",
 learned="The first filter without failure labels that is free at real noise and better than the policy on every outcome at 2x, but the value rarely drops far enough to trip a 50% barrier, so it prevents 8 of 27 topples where the hold-still value prevented 25. The action-level term fires on the policy's own actions. Next: a stronger barrier.",
 numbers=[
  {"label": "Successes at 1x", "value": "89 vs 85"},
  {"label": "Topples prevented at 2x", "value": "8 of 27"},
  {"label": "Edits per episode at 1x", "value": "0.9"},
 ],
 media=[], task="jenga",
 related=["judge-irrm-a1", "judge-irrm-a3", "act-lfc000"],
 source="FINDINGS L267: IRRM amendment 2",
))

N.append(dict(
 id="judge-irrm-a4",
 title="Longer-horizon (1.6 s) irreversibility value",
 status="info", date="2026-10-25",
 summary="A 1.6 s irreversibility value passed its gates and beat the 0.8 s value at a mild barrier (16 vs 19 topples) but stalled at the 90% barrier; the 0.8 s value stayed.",
 question="A longer undo horizon lets the value see slower consequences of a move. Would a 1.6 s irreversibility value beat the 0.8 s one in the filter?",
 setup=[
  "Margin from 1.6 s undo-test labels (held-out Spearman 0.745, AUC 0.969)",
  "Value trained with the same recipe; gate passed (AUROC 0.870, fresh decisions AUC 0.808)",
  "100 development episodes at 2x and 1x, barriers V' >= 0.5 V and V' >= 0.9 V",
  "Selection over all irreversibility arms by the registered rule",
 ],
 result="V' >= 0.5 V: 2x 16 topples / 75 successes / 68 strict, 1x 0 / 91 / 83. V' >= 0.9 V: 2x 4 / 52 / 40 with 34 time-outs, 1x 0 / 79 / 60 (fails the no-cost bar). The 0.8 s value at 0.5 / 0.8 / 0.9 V: 19 / 14 / 7 topples at 2x. The rule selected the 0.8 s value with V' >= 0.9 V (2x 7 / 72 / 58, 1x 1 / 90 / 80).",
 learned="The longer horizon helps at the same barrier but is far more sensitive to barrier strength. A later ablation found it matches the 90% barrier's topples at an 80% barrier (6 vs 7) without its success loss.",
 numbers=[
  {"label": "Decisions AUC", "value": "0.808"},
  {"label": "Topples at V' >= 0.5 V", "value": "16 vs 19"},
  {"label": "Time-outs at V' >= 0.9 V", "value": "34"},
 ],
 media=[], task="jenga",
 related=["judge-irrm-a3", "judge-abl1"],
 source="FINDINGS L264: IRRM amendment 4",
))

N.append(dict(
 id="judge-seed2tau3",
 title="Robustness to retraining the value",
 status="partial", date="2026-11-04",
 summary="The 2x topple cut held for every value seed (23-27 vs 61 for the policy); at real noise the other seeds lost 4-10 points of success.",
 question="The confirmed Jenga latent CBF filter (irreversibility value, 90% barrier) used one trained value. How much do results move with a different training seed, and with a looser (x1.05) undo threshold?",
 setup=[
  "Two values retrained with new seeds; one value with the undo threshold x1.05",
  "300 paired episodes (26800-27099) at 2x and at 1x noise, replay-audited",
  "Descriptive and pre-registered; the confirmed filter stays whatever the result",
  "Compared with the policy alone and the original seed",
 ],
 result="2x, topples / successes: policy 61 / 217; original seed 27 / 235; new seeds 25 / 226 and 23 / 225; threshold x1.05 22 / 234. Each seed vs policy: topples -12.0 / -12.7 pp (p < 1e-5). 1x: policy 7 / 257; original 5 / 265; new seeds 1 / 246 and 0 / 249; one new seed lost 6.3 pp of successes (p 0.013), the other 9.7 pp of strict successes (p 0.004), with more red-block falls.",
 learned="The topple reduction under stress is robust to the value seed, but the success edge at real noise is not: the other seeds edit 2-3x more and trade success for 0-1 topples. The paper rule became: report the seed spread and claim no success gain at real noise. A looser threshold costs no safety and has fewer time-outs.",
 numbers=[
  {"label": "Topples at 2x, all seeds", "value": "23-27"},
  {"label": "Policy topples at 2x", "value": "61"},
  {"label": "Success loss at 1x, other seeds", "value": "4-10 points"},
 ],
 media=[], task="jenga",
 related=["judge-abl3-1x", "judge-tau2", "repr-seed1", "tasks-h2h6"],
 source="FINDINGS L174: SEED2 / TAU3",
))

N.append(dict(
 id="judge-lcbfj1",
 title="Values with vs without failure labels, same filter",
 status="partial", date="2026-11-06",
 summary="In the same latent CBF filter with no fallback, values without failure labels let far fewer neighbours topple at 2x noise (25 and 45 vs 73); at real noise all tied.",
 question="Is a value learned without failure labels actually better than one learned from labelled topples when both run in the same filter? Three values were put in the Jenga latent CBF filter with no safety-actor fallback, each barrier set by the same calibration rule (no labels needed).",
 setup=[
  "Values: plain irreversibility (0.8 s, γ 0.1); irreversible fragility (1.6 s, γ 0.218 / 0.216); labelled value from the strengthened published baseline (γ 0.605 / 0.974)",
  "600 fresh paired episodes (27400-27999) at 2x and 1x noise, replay-audited",
  "Bar 1: both unlabelled values non-inferior to the labelled one at both noises; bar 2: irreversible fragility also non-inferior on success at 1x",
  "Policy alone run later on the same episodes",
 ],
 result="2x, topples / successes: irreversible fragility 25 / 473, plain irreversibility 45 / 482, labelled 73 / 476, policy alone 110 / 448. Irreversible fragility vs labelled: -8.0 pp topples (p 9e-8); irreversibility vs labelled -4.7 pp (p 0.004). At 1x topples tie (7, 10, 9) and the labelled value gets 1.7-2.7 more points of success; irreversible fragility's success lower bound (-5.26) missed the -5 bar, so bar 1 passed and bar 2 failed narrowly.",
 learned="Under stress, values without failure labels are much safer than a labelled value in the same filter at matched check-failure share and equal success; at real noise they tie on topples. Dropping the fallback cost every value about 3-4.5 success points at 2x. This is the paper's latent-section result (25 vs 73 vs 110).",
 numbers=[
  {"label": "Topples, irreversible fragility", "value": "25"},
  {"label": "Topples, plain irreversibility", "value": "45"},
  {"label": "Topples, labelled value", "value": "73"},
  {"label": "Topples, policy alone", "value": "110"},
 ],
 media=[],
 eq=CBF_EQ,
 eq_note=CBF_NOTE + " Here γ is set per value by the calibration rule.",
 task="jenga",
 related=["act-lfc000", "detect-hzn1", "tasks-jenga-policy-alone", "judge-acal1"],
 source="FINDINGS L150: LCBFJ1; L16 (policy alone on the same episodes)",
))

N.append(dict(
 id="judge-direction",
 title="Switch to a learned value with a barrier-style edit",
 status="info", date="2026-10-25",
 summary="Decision: picking the closest safe policy sample is too simple to generalise; the main line became a learned reachability value with a CBF-style edit.",
 question="By late October the best Jenga filter picked, among the policy's own sampled plans, the closest one that the imagined futures certified (the sample-picking filter). It worked, but relied on random sampling with no learned notion of danger.",
 setup=[
  "A decision, no experiment",
  "Direction: a learned reachability value, safety actor and CBF-style edit (latent safety filter methodology, or other reachability / Lyapunov / CBF methods), without failure labels",
  "Sample picking kept only as the baseline to beat",
  "Two studies of sample picking alone cancelled before running",
 ],
 result="Sample picking was confirmed as the reference (topples 112 → 18 on 600 fresh episodes). The new line produced the value trained without failure labels and the Jenga latent CBF edit (development topples 27 → 2).",
 learned="The learned value with a barrier edit became the main line on Jenga, and two of its ingredients (a value of irreversible fragility learned without labels, and an edit with no fallback) carried into the paper's latent section.",
 numbers=[],
 media=[], task="jenga",
 related=["act-psel", "judge-pconf", "judge-lf2", "act-lfc000"],
 source="FINDINGS L296: Direction (user, 2026-10-25 ~17:05); results/jenga/lflsf_LF4_protocol.json (motivation)",
))

N.append(dict(
 id="judge-irrm-a3",
 title="How strong the barrier should be",
 status="worked", date="2026-10-25",
 summary="With the irreversibility value, the 90% barrier cut 2x-noise topples 27 → 7 and cost nothing at real noise; it was selected.",
 question="The irreversibility value rarely drops below zero, so the barrier's strength decides how much it protects. The discrete-time CBF condition V(z') >= (1 - γ) V(z) was swept at three strengths.",
 setup=[
  "Always-on latent CBF edit with the 0.8 s irreversibility value",
  "Barriers V' >= 0.5 V, 0.8 V and 0.9 V",
  "100 development episodes at 2x and at 1x (imagined noise matched)",
  "Rule: fewest 2x topples among settings with no cost at 1x",
 ],
 result="2x, topples / successes / strict / time-outs / red-block falls: policy 27 / 64 / 58 / 2 / 12; 0.5 V 19 / 73 / 67 / 5 / 6; 0.8 V 14 / 78 / 68 / 7 / 6; 0.9 V 7 / 72 / 58 / 11 / 13 (topples 21 vs 1 discordant, p < 0.001) with 27.6 edits per episode. 1x: policy 5 / 85; all three cost nothing (0.9 V: 1 / 90).",
 learned="A stronger barrier buys protection for free at real noise; the rule picked 0.9 V, though 0.8 V had more strict successes (68 vs 58) and fewer red-block falls. This configuration (irreversibility value, 90% barrier) is the confirmed Jenga latent CBF filter of the later head-to-heads.",
 numbers=[
  {"label": "Topples at 2x", "value": "27 → 7"},
  {"label": "Successes at 1x", "value": "85 → 90"},
  {"label": "Edits per episode at 2x", "value": "27.6"},
 ],
 media=[],
 eq=CBF_EQ + r", \qquad 1 - \gamma \in \{0.5,\ 0.8,\ 0.9\}",
 eq_note=CBF_NOTE,
 task="jenga",
 related=["judge-irrm-a2", "judge-irrm-a4", "judge-abl1", "tasks-h2h5"],
 source="FINDINGS L266: IRRM amendment 3",
))

N.append(dict(
 id="judge-abl1",
 title="Barrier condition vs a simple level test",
 status="worked", date="2026-10-29",
 summary="With the same irreversibility value, level tests let 17-22 topples through at 2x noise vs 7 for the 90% barrier: the barrier condition is needed.",
 question="The published latent safety filter acts when the value falls below a level (V' < ε), while ours requires the value not to drop too fast (V' >= 0.9 V). With the same value, is the barrier condition what helps?",
 setup=[
  "Same irreversibility value; arms: edit when V' < 0, edit when V' < 0.3, switch to the safety actor at 0.3, ours at the 80% and 90% barriers",
  "100 paired development episodes (caveat: the 90% setting was chosen on these episodes), 2x and 1x noise",
  "Pre-registered question: is the CBF condition needed?",
  "Descriptive extra: the 1.6 s value at the 80% barrier",
 ],
 result="2x, topples / successes: level V' < 0 19 / 73; V' < 0.3 17 / 75; switch 22 / 67; 80% barrier 14 / 78; 90% barrier 7 / 72. Every level arm had more topples than the 90% barrier (p 0.002, 0.006, 0.0004). All arms cost nothing at 1x. The 1.6 s value at 80%: 6 / 77, matching the 90% barrier's topples without its success loss.",
 learned="The relative condition is needed: a value that rarely crosses zero cannot protect through a level test. The relative form also tolerates a global shift of V (a later lighting test pushed V below 0 almost everywhere with closed-loop results unchanged).",
 numbers=[
  {"label": "Level-test topples", "value": "17-22"},
  {"label": "90% barrier topples", "value": "7"},
  {"label": "1.6 s value at 80%", "value": "6"},
 ],
 media=[],
 eq=r"\text{level test: } V(z') > \epsilon \qquad \text{vs} \qquad \text{barrier: } V(z') \ge (1 - \gamma)\, V(z)",
 eq_note="V is the learned value in the world model's latent state, z' the imagined next latent under the policy's command, ε a fixed level and γ the barrier rate (0.1 or 0.2 here).",
 task="jenga",
 related=["judge-irrm-a3", "judge-abl2", "judge-acal1"],
 source="FINDINGS L258: ABL1",
))

N.append(dict(
 id="judge-abl2",
 title="Ablations: what makes the latent filter work",
 status="info", date="2026-11-01",
 summary="At 2x noise a noise-free check (59 topples) or averaging futures (58) was no better than the policy (61); the full filter had 27.",
 question="Which parts of the confirmed Jenga latent CBF filter carry its effect? Each arm removed or changed one part.",
 setup=[
  "300 paired episodes (26800-27099), 2x noise, replay-audited; descriptive and pre-registered",
  "Arms: barrier 50% / 80%, level test, 1.6 s value, hold-still fork margin value, no actor fallback, actor whenever the check fails, one-step projection, one noise-free future, mean over futures, soft-min",
  "Compared with the full filter (90% barrier, worst case over 8 noisy futures)",
 ],
 result="Topples / successes: policy 61 / 217; full filter 27 / 235; 50% barrier 60 / 216; 80% 48 / 226; level test 54 / 217; one noise-free future 59 / 219; mean over futures 58 / 211; soft-min 40 / 230; no fallback 26 / 236; 1.6 s value 9 / 222 (45 time-outs); hold-still fork margin value 3 / 95 (190 time-outs); actor on every failed check 6 / 133.",
 learned="The effect comes from the barrier strength and the worst case over noisy futures; the safety-actor fallback is not needed, which later allowed dropping it. Stricter variants trade topples for stalls.",
 numbers=[
  {"label": "Noise-free check topples", "value": "59"},
  {"label": "Mean of futures topples", "value": "58"},
  {"label": "Full filter topples", "value": "27"},
  {"label": "Policy topples", "value": "61"},
 ],
 media=[],
 eq=r"\min_{j = 1..8} V(z'_j) \ \ge\ 0.9\, V(z)",
 eq_note="The full filter's check: z'_j are 8 imagined next latents under noisy draws of the policy's command and V the irreversibility value; ablations replace the minimum with one noise-free future or the mean, or change 0.9.",
 task="jenga",
 related=["judge-abl1", "judge-abl3-1x", "act-abl2-nofb", "repr-vis1"],
 source="FINDINGS L213: ABL2",
))

N.append(dict(
 id="judge-acal1",
 title="One calibration rule for every barrier",
 status="partial", date="2026-11-02",
 summary="Matching each value's check-failure share on policy moves recovered every hand-picked barrier; irreversible fragility still lost 4.67 success points at 2x.",
 question="Each value had its barrier strength chosen by hand on development episodes. One rule needing no labels would make comparisons fair: choose γ so the check fails on the same share of the policy's own moves as the confirmed filter does.",
 setup=[
  "Calibration on 3000 recorded policy moves (the confirmed filter's check fails on 7.4% at 2x, 2.3% at 1x)",
  "Test: the irreversible fragility value at its calibrated barrier vs the confirmed filter (irreversibility value, 90% barrier)",
  "600 fresh paired episodes (27400-27999) at 2x and 1x, replay-audited",
  "Bars: non-inferior at 1x, non-inferior at 2x, and better than the confirmed filter",
 ],
 result="Matched γ values recovered every hand-picked barrier (0.100, 0.103, 0.105, 0.135, 0.207; irreversible fragility 0.218 at 2x, 0.216 at 1x). At 2x: topples 35 vs 38 (-0.5 pp) but successes 472 vs 500 (-4.67 pp, lower bound -7.87): failed; more red-block falls (p 0.038). At 1x: 11 vs 7 topples, successes -0.17 pp: passed.",
 learned="The calibration rule works without labels and removed an earlier real-noise cost (so that cost came from barrier strength, not the target), but irreversible fragility still did not come free on Jenga under stress. The confirmed filter stayed; the rule then set the barriers in the labelled-vs-unlabelled comparison.",
 numbers=[
  {"label": "Calibrated γ, irreversible fragility", "value": "0.218"},
  {"label": "Success change at 2x", "value": "-4.67 pp"},
  {"label": "Success change at 1x", "value": "-0.17 pp"},
 ],
 media=[],
 eq=r"\Pr_{a_\pi}\Big[\min_{j} V(z'_j) < (1 - \gamma)\, V(z)\Big] = \Pr_{a_\pi}\Big[\text{reference check fails}\Big]",
 eq_note="For each value, γ is chosen so its barrier check fails on the same share of 3000 recorded policy moves a_π as the confirmed filter's check at γ = 0.1 (7.4% at 2x noise); z'_j are the imagined next latents and V the value.",
 task="jenga",
 related=["detect-gfx1", "judge-lcbfj1", "judge-abl1"],
 source="FINDINGS L199: ACAL1",
))

N.append(dict(
 id="judge-gate2",
 title="Raising the warning gate's recall",
 status="failed", date="2026-10-25",
 summary="Every way to raise the undo-test gate's recall to 69% or more flagged 8.6-25% of safe grasps, above the 5% limit.",
 question="As a gate, the undo test caught about half of the moves before a topple (recall 50%) while flagging only 1.9% of safe grasps. Could recall rise without flagging the grasp?",
 setup=[
  "Offline development on recorded Jenga episodes, pre-registered",
  "A: a looser score (4x residual); B: undo test OR value below 0; AB: both",
  "Limits: at most 5% of safe grasping and 15% of other safe states flagged",
 ],
 result="Base: recall 50%, safe grasping 1.9%, safe open-gripper 8.3%. A: 69% / 8.6% / 19%; B: 69% / 21% / 14%; AB: 86% / 25% / 23%. None eligible; no confirmation run.",
 learned="Raising recall costs the grasp: the value is below 0 on about 10% of safe states, mostly while grasping. A later variant that adds the value only while the gripper is open passed.",
 numbers=[
  {"label": "Recall", "value": "69%"},
  {"label": "Safe grasp flags", "value": "8.6-25%"},
  {"label": "Limit", "value": "5%"},
 ],
 media=[], task="jenga",
 related=["detect-cf3", "detect-gate3", "detect-mask1"],
 source="FINDINGS L281: GATE2",
))

N.append(dict(
 id="judge-irr-gate",
 title="Edit only on moves the undo test flags",
 status="partial", date="2026-10-25",
 summary="Gating the latent CBF edit on the undo test kept 9 topples vs 2 always-on but raised successes 64 → 79 in development; it then failed its fresh head-to-head.",
 question="The always-on latent CBF edit with the hold-still fork margin value removed almost all development topples but stalled (21 time-outs). Gating it, so it edits only chunks whose plan the undo test flags as irreversible, might keep the protection and remove the stalls.",
 setup=[
  "100 development episodes at 2x, pre-registered",
  "Gated edit: the latent CBF edit (with safety-actor fallback) only in chunks the irreversibility test flags (7.9% of chunks)",
  "Variants: test plus a coarse-edit fix, plus a sideways steer",
  "Compared with the ungated edit and the labelled filter; the winner went to a fresh 600-episode head-to-head",
 ],
 result="Topples / successes / strict / time-outs: policy 27 / 64 / 58 / 2; gated edit 9 / 79 / 70 / 6; with coarse-edit fix 16 / 73 / 63 / 6; with steer 15 / 68 / 59 / 3; ungated 2 / 64 / 57 / 21; labelled filter 9 / 76 / 59. Gating kept 7 more topples but removed 15 of 21 stalls and added 15 successes. On 600 fresh episodes it failed both registered comparisons: not non-inferior to sample picking (36 vs 24 topples), and its success gain over the policy (+3.2 pp, lower bound -0.6) missed the bar.",
 learned="Gating trades a few topples for many successes, but the undo test fired in the 3 chunks before only 13 of the 36 fresh-test topples, so missed warnings, not bad edits, limited it. Later ablations showed the always-on edit, with a stronger barrier on an irreversibility value, is needed.",
 numbers=[
  {"label": "Gated: topples / successes", "value": "9 / 79"},
  {"label": "Always-on: topples / successes", "value": "2 / 64"},
  {"label": "Stalls removed", "value": "15 of 21"},
  {"label": "Fresh test topples vs sample picking", "value": "36 vs 24"},
 ],
 media=[], task="jenga",
 related=["detect-cf3", "act-lfc000", "tasks-h2h4", "judge-abl3-gate"],
 source="FINDINGS L284: IRR (pre-registered dev); L283 (fresh head-to-head)",
))

N.append(dict(
 id="judge-abl3-gate",
 title="Gating the confirmed filter on the undo test",
 status="failed", date="2026-11-03",
 summary="Gating the confirmed latent filter on the undo test let 19 of 34 prevented topples back (46 vs 27 at 2x) and was 7x slower per move.",
 question="The confirmed filter edits whenever its barrier check fails. Editing only when the undo test fires would mean far fewer edits; does it keep the protection?",
 setup=[
  "300 paired episodes (26800-27099), 2x and 1x, replay-audited; descriptive and pre-registered",
  "Arms: always-on (confirmed filter); the same filter gated on the undo test; the earlier gated filter (different value, 50% barrier, pure edit)",
  "Compute per move measured with 6 shards on one RTX 3090",
 ],
 result="2x, topples / successes: policy 61 / 217; always-on 27 / 235; gated 46 / 226 (+6.3 pp topples, p 0.009); earlier gated filter 16 / 238. The gate was open in 4.3% of chunks; 5.7 edits per episode vs 35.3. Compute 1.85-1.92 s per move (a 64-future undo test every chunk) vs 0.24-0.27 s. At 1x the earlier gated filter lost 8.0 pp of successes (p 0.006) and dropped the red block more often.",
 learned="The always-on edit is needed: the undo test flags only 4% of chunks and misses about half of the moves before a topple. The earlier gated filter is not free at real noise.",
 numbers=[
  {"label": "Gated topples at 2x", "value": "46"},
  {"label": "Always-on topples", "value": "27"},
  {"label": "Gate open", "value": "4.3% of chunks"},
  {"label": "Compute per move", "value": "1.85-1.92 vs 0.24-0.27 s"},
 ],
 media=[], task="jenga",
 related=["judge-irr-gate", "act-gate3-pure", "judge-abl3-1x"],
 source="FINDINGS L195: ABL3 (part 1)",
))

N.append(dict(
 id="judge-abl3-1x",
 title="Ablations at real noise",
 status="info", date="2026-11-03",
 summary="At real (1x) noise every ablation arm stayed within 3 pp of the full filter; the policy alone toppled only 7 of 300, too few to show a benefit.",
 question="The 2x ablations said barrier strength and the worst case over noisy futures carry the effect. Do those findings hold at the robot's measured (1x) noise?",
 setup=[
  "Same 300 paired episodes at 1x, imagined noise matched",
  "Arms from the 2x ablations: barrier 50% / 80%, level test, one noise-free future, mean of futures",
  "Compared with the full filter and the policy",
 ],
 result="Topples / successes: policy 7 / 257; full filter 5 / 265; 50% barrier 4 / 259; 80% 5 / 260; level test 6 / 259; noise-free 4 / 257; mean 5 / 262. All within 3 pp of the full filter (p >= 0.25). The weaker variants edited 3-10x less (1.1-4.2 vs 11.6 edits per episode). A rerun of the full filter matched an earlier run in 254 of 300 episodes (closed loop on the GPU is not bit-reproducible).",
 learned="Real noise cannot separate the variants because topples are rare there; the 2x conclusions are neither confirmed nor refuted at 1x.",
 numbers=[
  {"label": "Policy topples at 1x", "value": "7 of 300"},
  {"label": "Full filter topples", "value": "5"},
  {"label": "Edits per episode", "value": "11.6 vs 1.1-4.2"},
 ],
 media=[], task="jenga",
 related=["judge-abl2", "judge-abl3-gate", "judge-seed2tau3"],
 source="FINDINGS L195: ABL3 (part 2)",
))

N.append(dict(
 id="judge-tau2",
 title="Tighter undo threshold",
 status="failed", date="2026-11-01",
 summary="A value trained with a 15% tighter undo threshold had fewer topples (14 vs 27) but stalled the robot: successes 235 → 132 with 120 time-outs.",
 question="The undo test calls a move irreversible above a fixed threshold τ. A tighter τ makes more moves count as irreversible; would that make the filter safer?",
 setup=[
  "Value retrained on undo labels with τ x 0.85, used at the 90% barrier",
  "300 paired episodes (26800-27099), 2x noise, replay-audited",
  "Compared with the confirmed filter (τ x 1)",
 ],
 result="14 topples / 132 successes / 89 strict / 120 time-outs vs 27 / 235 (topples -4.3 pp, p 0.04; successes -34.3 pp), with 130 edits per episode. A looser τ x 1.05, tested later, had 22 topples / 234 successes and fewer time-outs.",
 learned="A tighter threshold makes the value cautious enough to stall; τ is not the lever for safety at fixed success.",
 numbers=[
  {"label": "Topples", "value": "14 vs 27"},
  {"label": "Successes", "value": "235 → 132"},
  {"label": "Time-outs", "value": "120"},
 ],
 media=[], task="jenga",
 related=["detect-tau1", "judge-seed2tau3", "judge-abl2"],
 source="FINDINGS L216: TAU2 (tau x0.85); L174 (looser threshold)",
))

N.append(dict(
 id="judge-pconf",
 title="Sample-picking baseline confirmed on fresh episodes",
 status="worked", date="2026-10-25",
 summary="The sample-picking filter cut topples 112 → 18 and raised successes 430 → 501 on 600 fresh episodes; a larger margin was not adopted.",
 question="Before the learned-value line, the best Jenga filter was sample picking: when the fork trigger fires, execute the closest of the policy's own sampled plans that the imagined futures certify (no fork up to 3x the errors). A pre-registered confirmation was needed before it could serve as the baseline to beat.",
 setup=[
  "600 fresh episodes (25000-25599), 2x noise, cluster",
  "Test 1: sample picking vs the policy alone; test 2: a 4x margin vs 3x",
  "Outcomes: neighbour topples, successes, strict successes, time-outs, red-block falls",
 ],
 result="Test 1 confirmed: topples 112 → 18 (11 vs 105 discordant, p 1e-20), successes 430 → 501 (+11.8 pp, lower bound +8.2), strict successes 371 → 422. Costs: time-outs 16 → 36, red-block falls after extraction 65 → 81. Test 2 failed: the 4x margin had 13 topples (p 0.22) but successes -2.2 pp (lower bound -5.5) and 56 time-outs.",
 learned="Sample picking was confirmed as the strong baseline that the filters built on values without failure labels had to beat.",
 numbers=[
  {"label": "Topples", "value": "112 → 18"},
  {"label": "Successes", "value": "430 → 501"},
  {"label": "Time-outs", "value": "16 → 36"},
 ],
 media=[], task="jenga",
 related=["act-psel", "judge-h2h3", "judge-direction"],
 source="FINDINGS L288: pconf",
))

N.append(dict(
 id="judge-h2h3",
 title="Sample-picking baseline vs the labelled latent filter",
 status="worked", date="2026-10-25",
 summary="On 600 fresh episodes the sample-picking filter beat the faithful labelled latent safety filter: topples 24 vs 57, successes 489 vs 424.",
 question="Two references existed: the sample-picking filter and the faithful re-implementation of the published latent safety filter (labelled topples, switch to a safety actor). A head-to-head decided which is the stronger baseline.",
 setup=[
  "600 fresh paired episodes (25600-26199), 2x noise, cluster, pre-registered",
  "Arms: policy alone, sample picking, labelled latent filter (threshold 0.30)",
 ],
 result="Topples / successes / strict successes: policy 96 / 449 / 378; sample picking 24 / 489 / 411; labelled 57 / 424 / 335. Sample picking vs labelled: topples -5.5 pp (p 1.4e-4), successes +10.8 pp, strict +12.7 pp. The labelled filter vs the policy: topples -6.5 pp but successes -4.2 pp.",
 learned="Sample picking is the stronger reference; the labelled filter prevents topples but costs successes. These episodes then hosted the new filters' head-to-head.",
 numbers=[
  {"label": "Topples", "value": "24 vs 57"},
  {"label": "Successes", "value": "489 vs 424"},
  {"label": "p (topples)", "value": "1.4e-4"},
 ],
 media=[], task="jenga",
 related=["judge-pconf", "judge-lsf-stage2", "tasks-h2h4"],
 source="FINDINGS L286: h2h3",
))

N.append(dict(
 id="judge-lsf-pub",
 title="Published latent safety filter, exactly as published",
 status="failed", date="2026-10-25",
 summary="Both faithful versions of the published latent safety filter failed the offline gate (actor saturated 100%) and had no effect at any threshold (26-28 topples vs 27).",
 question="A fair comparison needs the published method as published, not only a strengthened version. Two faithful training schedules were run: the paper's (constant discount 0.9999) and the authors' code (discount 0 warm-up, then 0.95).",
 setup=[
  "Pre-registered, with a fidelity audit",
  "Offline gate: safety-actor saturation below 20%, value after the actor above holding still, AUROC",
  "Exploratory threshold sweep (0.1-0.5) on 100 development episodes at 2x with the code schedule, despite the failed gate",
  "Runtime rule as published: one imagined next latent; apply the policy if V > ε, else the safety actor, every model step",
 ],
 result="Paper schedule: actor saturated on 100% of outputs, value diverged (median -2.74), AUROC 0.72. Code schedule: actor saturated 100% (bang-bang), value after actor 0.87 vs hold 0.84, AUROC 0.75, failing only on saturation. Closed loop: 26-28 topples at every threshold vs 27 for the policy (median V 0.84; the overrides did not prevent topples). On the same episodes the strengthened labelled version had 9 topples and our irreversibility filter 7.",
 learned="This matches the uncertainty-aware follow-up's own finding that plain latent safe filtering is the weaker filter. The strengthened labelled baseline (uncertainty-aware, pessimistic over noisy transitions) stayed the reference.",
 numbers=[
  {"label": "Actor saturated", "value": "100%"},
  {"label": "Topples vs policy", "value": "26-28 vs 27"},
  {"label": "AUROC (paper / code schedule)", "value": "0.72 / 0.75"},
 ],
 media=[],
 eq=r"a_t = \begin{cases} a_\pi & \text{if } V(\hat{z}_{t+1}) > \epsilon \\ \mu(z_t) & \text{otherwise} \end{cases}",
 eq_note="\\hat{z}_{t+1} is the world model's one imagined next latent under the policy's command a_π, V the learned safety value, ε the threshold and μ the safety actor applied at the current latent z_t.",
 task="jenga",
 related=["judge-lsf-stage2", "judge-lsf-build", "judge-rlab1"],
 source="FINDINGS L265: LSF as published (pre-registered); L263 (authors' schedule, threshold sweep)",
))

N.append(dict(
 id="judge-rlab1",
 title="Labelled baselines with red-block falls as failures",
 status="failed", date="2026-10-31",
 summary="Counting red-block falls as failures made both labelled baselines degenerate: one timed out in all 600 episodes; 78 of 99 red-fall futures began with the block flat.",
 question="The labelled baselines were trained on neighbour topples only, so they had no reason to avoid knocking the red block over. Adding red-block falls to their failure labels should make the comparison fairer.",
 setup=[
  "Both labelled baselines (uncertainty-aware and as published) retrained with red-block falls as failures",
  "The decisive head-to-head's 600 episodes, 2x and 1x, replay-audited",
  "Registered bar: fewer red-block falls",
 ],
 result="2x, topples / successes / time-outs: relabelled uncertainty-aware baseline 28 / 291 / 274 (original 72 / 428 / 30); relabelled published baseline 0 / 0 / 600 at both noises. The bar was met only because they rarely or never extracted the block. Diagnosis: the published value collapsed (V = -1.1 at every first decision); the relabelled classifier was negative on 15.2% of training starts (3.1% before); 78 of 99 red-fall-only futures started with the block already lying flat.",
 learned="The red label lacked the start-eligibility rule the neighbour label has, so futures that were failures from their first frame flooded training. This was our implementation, not evidence against labelled values; the fix (label only upright, unextracted blocks, plus a start-state value gate) followed.",
 numbers=[
  {"label": "Time-outs, published baseline", "value": "600 of 600"},
  {"label": "Red-fall futures flat at start", "value": "78 of 99"},
  {"label": "Successes, uncertainty-aware (2x)", "value": "428 → 291"},
 ],
 media=[], task="jenga",
 related=["judge-rlab2", "judge-lsf-pub", "tasks-h2h5"],
 source="FINDINGS L228: RLAB1",
))

N.append(dict(
 id="judge-rlab2",
 title="Fixed red-fall label: a fair labelled baseline",
 status="worked", date="2026-11-02",
 summary="With the corrected red-fall label the labelled baseline got stronger (red falls -4.8 pp); our filter still had fewer 2x topples (44 vs 62) and tied at real noise.",
 question="After the broken relabelling, the red-fall label was fixed so the labelled baseline could also learn to avoid dropping the red block, giving a fair comparison with the Jenga latent CBF filter.",
 setup=[
  "Red label only for futures whose red block starts upright and not yet extracted",
  "Value gate on start-state values before any closed loop (both passed)",
  "Development sweep chose the threshold; then the decisive head-to-head's 600 episodes at 2x and 1x, replay-audited",
  "Compared with the confirmed Jenga latent CBF filter (irreversibility value, 90% barrier)",
 ],
 result="Offline red-fall recall 0.916 (before 0.036). 2x, topples / successes / strict / red-block falls: policy 118 / 426 / 362 / 67; our filter 44 / 477 / 384 / 48; fixed labelled baseline 62 / 457 / 346 / 54; original 72 / 428 / 331 / 83. The fix cut red falls 4.8 pp vs the original (p 0.0023). Ours vs the fixed baseline at 2x: topples -3.0 pp (one-sided p 0.036), strict successes +6.3 pp (p 0.023); at 1x all p >= 0.27 (topples 2 vs 1).",
 learned="With a correct label the labelled baseline catches up on red-block falls and at real noise; the edge of our filter without failure labels is now mainly fewer topples under stress and more strict successes.",
 numbers=[
  {"label": "Our topples at 2x", "value": "44"},
  {"label": "Fixed baseline topples at 2x", "value": "62"},
  {"label": "Red falls vs original baseline", "value": "-4.8 pp"},
 ],
 media=[], task="jenga",
 related=["judge-rlab1", "tasks-h2h5", "judge-lcbfj1"],
 source="FINDINGS L203: RLAB2",
))
