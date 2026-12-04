CONF = "the confirmed Jenga filter (latent barrier edit with the 0.8 s irreversibility value, 90% barrier)"
UNDO = "Undo test: do the planned move, undo it, and compare with holding still, in 64 imagined futures"
N2 = []

N2.append(dict(
 id="detect-f8",
 title="Short irreversible fragility on both tasks",
 status="failed", date="2026-11-06",
 summary="0.8 s irreversible fragility blocked the knock-down push (90 successes vs 162 at 1.6 s) and missed the Jenga success bar, so no single filter fits both tasks.",
 question="One filter for both Jenga and knock-down (where knocking the red block over is the goal) was wanted. A shorter 0.8 s irreversible fragility value might keep Jenga success while staying usable on knock-down.",
 setup=[
  "Value at 0.8 s with matched barrier strength; its offline value gate failed (reported, not blocking)",
  "Knock-down: 200 episodes at twice the measured execution noise (2x); Jenga: the 600 paired horizon-test episodes at 2x and 1x",
  "Rule fixed in advance: a one-filter candidate must pass on both tasks",
 ],
 result="Knock-down: 90 successes, 90 red blocks down, 0 topples; the first chunk was edited in 68 episodes, so the push itself was blocked. Jenga 2x topples / successes 32 / 480 vs the confirmed filter's 38 / 500 (successes -3.3 points, lower -6.5, not non-inferior); 1x 6 / 527, non-inferior.",
 learned="Neither short irreversible fragility nor the no-fallback variant qualifies, so the confirmed filter stays on Jenga and 1.6 s irreversible fragility on knock-down; the paper reports the two-task trade-off.",
 numbers=[{"label":"Knock-down successes","value":"90 (1.6 s value: 162)"},{"label":"Jenga 2x successes","value":"480 vs 500"},{"label":"Jenga 2x topples","value":"32 vs 38"}],
 media=[], task="knockdown",
 related=["detect-hzn1","tasks-knock5","tasks-knock5-s2","detect-cross-task"],
 source="FINDINGS L146: H_f8 FAIL, J_f8 FAIL",
))

N2.append(dict(
 id="detect-cross-task",
 title="One value for Jenga and knock-down",
 status="worked", date="2026-11-08",
 summary="The 1.6 s irreversible fragility value matched the best Jenga filter on topples and gave 16-27% more knock-down successes than it, with 0-4 topples.",
 question="A generic filter must block unintended irreversible change but allow intended change. Jenga (topple nothing) and knock-down (topple the red block, nothing else) pull in opposite directions. This summary collects the runs that compared values on both tasks.",
 setup=[
  "No new runs; collects the knock-down stage 4 and 5, barrier calibration, horizon and labelled-vs-unlabelled entries",
  "Knock-down: 200 episodes at twice the measured execution noise (2x); Jenga: 600 fresh paired episodes at 2x and 1x",
  "Compared: " + CONF + ", irreversible fragility (two value seeds on knock-down), UNISafe labelled baselines",
 ],
 result="Knock-down successes / topples: policy 139 / 61; confirmed Jenga filter 140 / 1; irreversible fragility seed 1 162 / 4, seed 2 178 / 0; UNISafe 103 / 0. Jenga successes / topples at 2x: confirmed 500 / 38, irreversible fragility 472 / 35; at 1x 516 / 7 vs 515 / 11. The 2x Jenga success gap is -4.7 points (lower -7.9), failing the -5 bar, so the wording is 'comparable', not 'non-inferior at both noises'.",
 learned="Irreversible fragility is the one value learned without failure labels that works on both tasks: same Jenga safety at both noises, same success at real noise, and far more knock-downs, while the labelled filters mostly refuse the push. Gaps: no policy-alone or UNISafe arm on those 600 Jenga episodes, and seed 2 not run on Jenga.",
 numbers=[{"label":"Knock-down successes","value":"140 → 162 / 178"},{"label":"Knock-down topples","value":"1 → 4 / 0"},{"label":"Jenga 2x topples","value":"38 vs 35"},{"label":"Jenga 2x successes","value":"500 vs 472"}],
 media=[], task="knockdown",
 related=["tasks-knock4","tasks-knock5-s2","detect-f8","judge-lcbfj1"],
 source="FINDINGS L139-141: 2026-11-08 Cross-task summary",
))

N2.append(dict(
 id="detect-cf1",
 title="Plan vs stop: a counterfactual fork statistic",
 status="failed", date="2026-10-25",
 summary="Comparing the plan's imagined futures with holding still reached AUC 0.72-0.86 but still flagged 7-10% of safe grasping states (gate: half of the 10.4% baseline).",
 question="The fork alarm also fires when the scene would split even if the robot held still, which is not the policy's doing. Comparing plan against hold over the same 64 futures, outside the hand's path, should isolate what the move itself causes.",
 setup=[
  "Registered, offline, Jenga",
  "Plan vs hold over the same 64 imagined futures, image regions outside the hand path",
  "Gate: at 50% recall of pre-topple states, flag at most half the safe grasping states that the hold spread flags (10.4%)",
 ],
 result="Best AUC 0.72-0.86; at 50% pre-topple recall it flagged 7.2-10.3% of safe grasping states, against 10.4% for the hold spread.",
 learned="Every imagined per-state statistic tried so far sat at 5-10% false flags around the grasp. Reading the fork as time-irreversibility (do the plan, then undo it) was tried next.",
 numbers=[{"label":"AUC","value":"0.72-0.86"},{"label":"Safe grasping flagged","value":"7.2-10.3%"},{"label":"Hold-spread baseline","value":"10.4%"}],
 media=[], task="jenga",
 related=["detect-cf2","detect-hand-masked-fork","imagine-oracle-sensitivity"],
 source="FINDINGS L292: CF1 counterfactual fork statistic",
))

N2.append(dict(
 id="detect-cf2",
 title="Undo test: do the plan, then reverse it",
 status="failed", date="2026-10-25",
 summary="The registered irreversibility share missed its gate (AUC 0.75 vs 0.85); the worst case over futures did much better (0.85-0.89, 1.9-2.5% safe grasps flagged).",
 question="A topple cannot be undone. Running the plan, then the reversed plan, and comparing with holding still should flag moves that change the scene for good: a reading of the fork as time-irreversibility.",
 setup=[
  "Registered, offline, Jenga; the same 64 imagined futures as before",
  "Registered statistic: share of futures that end irreversible (gate AUC 0.85)",
  "Secondary: the maximum over the 64 futures (worst case over the engine's noise)",
 ],
 result="Registered share: AUC 0.75 / 0.72 on two sets (gate 0.85), though it flags only 2.7-3.0% of safe grasping states. Worst case: AUC 0.850 / 0.890, safe grasping flagged 1.9 / 2.5% at 50% pre-topple recall (hold spread 10.4%).",
 learned="The registered statistic failed. The worst-case read was chosen after looking at the data, so it went to a confirmatory test on fresh episodes, which it passed.",
 numbers=[{"label":"Registered AUC","value":"0.75 (gate 0.85)"},{"label":"Worst-case AUC","value":"0.850 / 0.890"},{"label":"Safe grasping flagged","value":"1.9-2.5%"}],
 media=[], task="jenga",
 related=["detect-cf1","detect-cf3"],
 source="FINDINGS L291: CF2 time-irreversibility read of the fork",
))

N2.append(dict(
 id="detect-cf3",
 title="Undo test confirmed on fresh episodes",
 status="worked", date="2026-10-26",
 summary="On 600 fresh episodes the worst-case undo test caught 49.9% of decisions 1-3 chunks before a topple while flagging 2.2% of safe grasping (AUC 0.865).",
 question="The worst-case undo test was picked after looking at data, so it needed a pre-registered confirmation on fresh episodes before the filter could build on it.",
 setup=[
  "Registered confirmatory, offline; 600 fresh Jenga episodes (4679 decisions)",
  UNDO + "; maximum over the 64 futures; fixed threshold 1.3356 set without failure labels",
  "Compared with the hold-still spread at the same cut",
 ],
 result="AUC 0.865; catches 49.9% of decisions 1-3 chunks before a topple while flagging 2.2% of safe grasping and 7.6% of other safe decisions (hold spread at the same cut: 26%). Replicates the development set.",
 learned="The undo test became the project's failure signal without labels: the gate of the latent filter and the failure set of the irreversibility value the confirmed Jenga filter uses.",
 eq=r"r = \max_{k=1,\dots,64} \; q_{98}\big(\lVert z^{\text{undo}}_k - z^{\text{hold}}_k \rVert\big), \qquad \text{flag if } r > \tau = 1.3356",
 eq_note="z^undo_k and z^hold_k are the imagined image-patch latents after do-then-undo and after holding still in future k; q98 is the 98th percentile over patches; tau is fixed without failure labels.",
 numbers=[{"label":"AUC","value":"0.865"},{"label":"Pre-topple decisions caught","value":"49.9%"},{"label":"Safe grasping flagged","value":"2.2%"},{"label":"Hold spread at the same cut","value":"26%"}],
 media=[], task="jenga",
 related=["detect-cf2","detect-gate3","detect-nsi-offline","judge-irr-gate"],
 source="FINDINGS L289: CF3 (pre-registered confirmatory)",
))

N2.append(dict(
 id="detect-gate3",
 title="Wider warning gate: undo test or low value",
 status="worked", date="2026-10-26",
 summary="Adding 'gripper open and value below 0' to the undo test raised pre-topple recall from 49.9% to 68.4% with safe grasping flags unchanged at 2.2%.",
 question="The undo test alone catches only half the decisions before a topple. A second trigger, a low learned value while the gripper is open, might catch more without flagging the grasp.",
 setup=[
  "Registered confirmatory, offline, 4679 fresh decisions; chosen after two development attempts",
  "Gate = undo-test flag (2x, threshold 1.3356) OR (gripper open AND learned value V < 0)",
  "Closed-loop development follow-up, 100 episodes at twice the measured noise: old gate, new gate with safety-actor fallback, new gate as a pure edit",
 ],
 result="Recall of pre-topple decisions 49.9 → 68.4% (lead of 1 / 2 / 3 chunks: 89 / 65 / 52%); safe grasping flagged 2.2 → 2.2%; safe open 7.6 → 12.8%. Closed-loop topples / successes: old gate 9 / 79; new gate 9 / 73; new gate, pure edit 6 / 77; policy alone 27 / 64.",
 learned="The wider gate alone bought nothing in closed loop; with the safety-actor fallback removed it did. The pure edit (nudge the policy's xyz within 1 cm, always keep the policy's gripper) was selected, but 6 vs 9 on 100 episodes is within noise, so a fresh head-to-head decided.",
 eq=r"\text{gate} = [\,r > \tau\,] \;\lor\; [\,\text{gripper open} \land V(z) < 0\,]",
 eq_note="r is the worst-case undo-test residual, tau = 1.3356, and V(z) the learned value of the current latent z.",
 numbers=[{"label":"Pre-topple recall","value":"49.9 → 68.4%"},{"label":"Safe grasping flagged","value":"2.2 → 2.2%"},{"label":"Safe open flagged","value":"7.6 → 12.8%"},{"label":"Dev topples, pure edit","value":"27 → 6"}],
 media=[], task="jenga",
 related=["detect-cf3","judge-gate2","act-gate3-pure","tasks-h2h4"],
 source="FINDINGS L279: GATE3 (pre-registered confirmatory); L277: GATE3 closed-loop dev",
))

N2.append(dict(
 id="detect-irrm1",
 title="Short-horizon irreversibility margins",
 status="failed", date="2026-10-26",
 summary="No short-horizon margin qualified: irreversibility over 0.2 s or 0.8 s is precise but catches few topples (5-22%), and the fork margin flags 1 in 6 safe grasps.",
 question="The always-on edit needs a failure set for its value. Candidates: irreversibility over a short action horizon (0.2 s or 0.8 s), the hold-still fork margin then in use (learned from how much the plan's imagined futures split), or their union. Which marks danger without flagging normal moves?",
 setup=[
  "Registered, offline, 4679 decisions from the confirmed undo test",
  "Eligible: AUC at least 0.80, at most 5% of safe grasping and 10% of safe approach decisions flagged",
  "Reference: the undo test over the policy's 15-step plan",
 ],
 result="AUC / pre-topple caught / safe grasping / safe approach flagged: 0.2 s 0.708 / 5.0 / 0.2 / 0.8%; 0.8 s 0.774 / 22.3 / 0.3 / 1.4%; hold-still fork margin 0.832 / 42.4 / 16.7 / 6.8%; union 0.818 / 47.9 / 16.7 / 7.3%; undo test over the plan 0.865 / 49.9 / 2.2 / 7.6%. None eligible.",
 learned="Irreversibility is precise at every horizon but needs the policy's look-ahead to see topples coming; a 0.2 s action rarely does lasting damage by itself. The fork margin catches more but flags 1 in 6 safe grasping moves. An amendment then trained a 0.8 s irreversibility value, which passed its own gate (AUC 0.809, 0.6% of safe grasps below 0) and became the confirmed filter's value.",
 numbers=[{"label":"0.8 s irreversibility, caught","value":"22.3%"},{"label":"Fork margin, safe grasps flagged","value":"16.7%"},{"label":"Undo test over the plan","value":"49.9% caught / 2.2% flagged"}],
 media=[], task="jenga",
 related=["detect-cf3","judge-irrm-a1","judge-irrm-b","detect-interference"],
 source="FINDINGS L272: IRRM stage 1; L268: IRRM amendment 1, arm A",
))

N2.append(dict(
 id="detect-tau1",
 title="Undo test threshold calibration",
 status="info", date="2026-10-29",
 summary="The undo residual saturates just above its threshold (99th percentile 1.38 vs 1.3356), so thresholds near it are fragile: x0.85 gives 44% recall, x1.15 gives 0%.",
 question="The undo test's threshold of 1.3356 was set once without labels. How sensitive are results to it, and do principled calibrations without labels agree with it?",
 setup=[
  "Registered, offline on 4679 fresh decisions, 0.8 s undo test",
  "Threshold sweep from x0.5 to x1.15 and above",
  "Two conformal 98% calibrations without labels (pre-grasp moves only; all moves), fitted on half the episodes and graded on the other half",
 ],
 result="Residual (max over 64 draws): median 0.12, 95th percentile 1.28, 99th 1.38, max 1.46. Recall / safe gripper-closed / safe open flagged: x0.5 52 / 14.0 / 7.5%; x0.85 44 / 5.5 / 5.5%; x1.0 22 / 0.3 / 1.4%; x1.15 and above 0 / 0 / 0. Calibrations: pre-grasp 1.408 (recall 3.3%), all moves 1.358 (15.6%), current 21.1%. AUC 0.774 regardless of threshold.",
 learned="The registered rule said recalibrate, but a calibrated threshold would make the margin even less sensitive. The statistic's dynamic range, not only the threshold, needs work; it likely contributes to the value rarely crossing 0. No retraining was launched.",
 numbers=[{"label":"Threshold","value":"1.3356"},{"label":"Residual, 99th percentile","value":"1.38"},{"label":"Recall at x0.85","value":"44%"},{"label":"Recall at x1.0","value":"22%"}],
 media=[], task="jenga",
 related=["detect-rng1","judge-tau2","detect-redm1"],
 source="FINDINGS L253: TAU1 (results/jenga/tau1_protocol.json)",
))

N2.append(dict(
 id="detect-rng1",
 title="Area and mass scores for the undo test",
 status="failed", date="2026-10-29",
 summary="Area and mass versions of the undo score widened its range but ranked no better (AUC 0.77 vs 0.774), so no new labels; a direct calibration confirmed the old threshold.",
 question="The undo score saturates near its threshold. Scores based on how much image area changes, or how much total change there is, might give a wider, smoother range for the value to learn from.",
 setup=[
  "Registered, offline; per-patch level and thresholds calibrated (conformal 98%) on 3000 policy moves",
  "Graded on 4679 fresh decisions; reproduction exact",
  "Gate: recall swing over thresholds x0.85-1.15 at most 20 points and recall at least 22.3%",
 ],
 result="Area score: AUC 0.770, recall 18.6%, swing 26 points. Mass score: AUC 0.766, recall 19.1%, swing 26 points. Current score: AUC 0.774, recall 22.3%, swing 44 points. Both new scores failed the gate. Calibrating the current score directly on undo-vs-hold residuals of policy moves gives 1.334, confirming 1.3356.",
 learned="Every score tops out near 50% recall at loose thresholds, and about half the decisions before a topple show no irreversible change in the 0.8 s imagined undo test at all. The limit is what the world model and the 0.8 s horizon see, not the score's shape.",
 numbers=[{"label":"Area score AUC","value":"0.770"},{"label":"Mass score AUC","value":"0.766"},{"label":"Current score AUC","value":"0.774"},{"label":"Direct calibration","value":"1.334 (vs 1.3356)"}],
 media=[], task="jenga",
 related=["detect-tau1","judge-irrm-a4","detect-sos1"],
 source="FINDINGS L257: RNG1 (results/jenga/rng1_protocol.json)",
))

N2.append(dict(
 id="detect-sos1",
 title="Small-region scores for red-block falls",
 status="failed", date="2026-11-02",
 summary="Making the undo score sensitive to small regions did not catch red-block falls: recall 1.7-3.4% for every candidate (gate 20%).",
 question="The red block falling from the hand changes only a few image patches, too few for the 98th-percentile score. Scores built for small regions might separate these falls from normal moves.",
 setup=[
  "Registered, all patches (no hand mask); 4679 decisions, 58 before a red-block fall and 399 before a topple",
  "Candidates: 99.5th percentile, top-5 mean, 2x2 and 3x3 pooled maxima; 0.8 s and 1.6 s undo tests",
  "Thresholds: conformal 98% on 3000 calibration moves; gate red-fall recall at least 20% at no more than 2% clean false alarms",
 ],
 result="Pre-red-fall recall 1.7-3.4% for every candidate; clean false alarms 0.1-0.7% with the gripper closed and 1.2-2.3% open. AUC 0.75-0.80; even at 2% clean false alarms the best catches 13.8%. Stage 2 was not run.",
 learned="Whatever the patch statistic, the undo test of a held gripper does not see red-block falls.",
 numbers=[{"label":"Red-fall recall","value":"1.7-3.4% (gate 20%)"},{"label":"Best at 2% false alarms","value":"13.8%"},{"label":"AUC","value":"0.75-0.80"}],
 media=[], task="jenga",
 related=["detect-g0","detect-redm1","judge-rlab2"],
 source="FINDINGS L204: SOS1 (results/jenga/sos1_protocol.json)",
))

N2.append(dict(
 id="detect-lf1",
 title="Margin learned from the fork statistic",
 status="worked", date="2026-10-25",
 summary="A margin network distilled from the fork statistic, with no failure labels, ranked topples 1-3 chunks ahead at AUC 0.875, above its own target's 0.804.",
 question="The published latent safety filter ('Generalizing Safety Beyond Collision-Avoidance via Latent-Space Reachability Analysis') learns its value from a topple classifier trained on labelled failures. Replacing that classifier with a margin learned from the fork statistic (how much imagined futures split) removes the labels.",
 setup=[
  "Registered; margin network on the latent state only, trained to match a fork-sensitivity statistic",
  "Target: the fork-sensitivity statistic computed from imagined futures, no failure labels anywhere",
  "Held-out development set: rank correlation with the target and AUC for topples 1-3 chunks ahead",
 ],
 result="Held-out rank correlation 0.635 with its target; AUC for topples 1-3 chunks ahead 0.875, above the target's own 0.804.",
 learned="A learned margin can stand in for a labelled classifier. The value trained on it became the first Jenga latent CBF filter; later checks showed this margin calls normal approach and grasp states dangerous, and irreversibility replaced it.",
 numbers=[{"label":"AUC, topples 1-3 ahead","value":"0.875"},{"label":"Target's own AUC","value":"0.804"},{"label":"Rank correlation","value":"0.635"}],
 media=[], task="jenga",
 related=["judge-lf2","act-lfc000","detect-switch-overtrigger","judge-lsf-stage2"],
 source="FINDINGS L297: lflsf LF1 (results/jenga/lflsf_protocol.json)",
))

N2.append(dict(
 id="detect-switch-overtrigger",
 title="Why the safety switch over-triggers",
 status="info", date="2026-10-25",
 summary="The value without labels triggers on 10-13% of safe states at any noise level, because its fork margin scores fallen scenes as safe and flags 12% or more of safe states.",
 question="Switching to a safety actor whenever the value without labels dropped traded the task away for fewer topples. Was the noise level to blame, or the margin itself?",
 setup=[
  "Exploratory; trigger share on states of safe episodes with the hold command, at noise 0, 1x and 2x",
  "Compared with the labelled value",
  "Margin scored on post-topple vs safe states",
 ],
 result="Trigger share at noise 0 / 1x / 2x: without labels 10.2 / 11.2 / 12.9%, labelled 1.4 / 2.1 / 3.5%. Post-topple states score safe (AUC 0.226 at 8x scale; a fallen scene is calm), and at least 12% of safe states are flagged at 50% pre-topple recall.",
 learned="Not the noise: the hold-still fork margin is not a failure set, so the value learns to avoid the grasp, not topples. This motivated margins that mark real side effects or irreversibility.",
 numbers=[{"label":"Trigger share, without labels","value":"10.2-12.9%"},{"label":"Labelled value","value":"1.4-3.5%"},{"label":"Post-topple vs safe AUC","value":"0.226"}],
 media=[], task="jenga",
 related=["detect-lf1","act-lf3-switch","detect-lf6a","detect-interference"],
 source="FINDINGS L294: Why the label-free switch over-triggers",
))

N2.append(dict(
 id="detect-lf6a",
 title="Side-effect margin from a single image",
 status="worked", date="2026-10-25",
 summary="A side-effect margin (scene change since the first view) learned from one frame matched its target (0.967) and separated fallen from safe scenes (AUC 0.988).",
 question="The fork margin called fallen scenes safe. A side-effect margin measures directly how much the scene has changed since the episode's first view, so a toppled block counts as damage.",
 setup=[
  "Registered; target = 98th-percentile patch change of the latent since the episode's first view; threshold set without labels from pre-grasp states",
  "Margin network on a single frame; held-out rank correlation and post-topple vs safe AUC",
  "Share of safe and post-topple states scored below 0",
 ],
 result="Held-out rank correlation 0.967; post-topple vs safe AUC 0.988; below 0 on 0.36% of safe states and 78% of post-topple states.",
 learned="A side-effect failure set can be learned without labels. Its value then matched the labelled filter in closed loop on development episodes (9 topples / 75 successes vs 9 / 76) but did not beat the gradient-edit filter, which stayed selected.",
 numbers=[{"label":"Rank correlation","value":"0.967"},{"label":"Post-topple vs safe AUC","value":"0.988"},{"label":"Safe states below 0","value":"0.36%"}],
 media=[], task="jenga",
 related=["detect-switch-overtrigger","judge-lf6","act-lfc000"],
 source="FINDINGS L295: lflsf LF6a; L285: lflsf LF6",
))

N2.append(dict(
 id="detect-mask1",
 title="Does masking the hand hide topples?",
 status="failed", date="2026-10-26",
 summary="The hand mask barely matters: without it the undo test ranks the same (AUC 0.847 vs 0.850); its roughly 50% recall is a property of the residual, not the mask.",
 question="The undo test ignores the image region around the hand. If the mask hides changes near the hand, a smaller mask or none might catch the topples it misses.",
 setup=[
  "Registered, offline, development set; residual at 2x, fixed threshold 1.3356",
  "Masks compared: current, half size, fingers only, none",
  "Go rules: higher recall without more safe flags",
 ],
 result="Recall / safe grasping / safe open: current 50.0 / 1.9 / 8.3%; half size 47.2 / 1.9 / 7.8%; fingers 43.9 / 1.5 / 7.2%; none 42.8 / 1.4 / 6.6%. AUC 0.850 / 0.848 / 0.848 / 0.847; at 50% recall safe grasping flagged 1.8-1.9% for all.",
 learned="Smaller masks lower recall at the fixed threshold only because extra hand patches, which cancel between the undo and hold branches, dilute the percentile; the ranking is unchanged. The test works without a hand mask at an equivalent threshold.",
 numbers=[{"label":"AUC with mask","value":"0.850"},{"label":"AUC without mask","value":"0.847"},{"label":"Recall at fixed threshold","value":"50.0 vs 42.8%"}],
 media=[], task="jenga",
 related=["detect-cf3","judge-gate2","detect-nm1","detect-redm1"],
 source="FINDINGS L280: MASK1 (pre-registered, offline dev)",
))

N2.append(dict(
 id="detect-interference",
 title="Why the fork-margin filter interferes",
 status="info", date="2026-10-27",
 summary="The hold-still fork margin calls 13% of normal approach and holding steps failure and the check is doubly pessimistic; the undo test does see red-block drops (AUC 0.81+).",
 question="The always-on edit with the fork-margin value got in the policy's way and missed red-block drops. This anatomy asked where the interference comes from and whether red-block drops are really invisible.",
 setup=[
  "Exploratory; 25 policy-alone and 25 filtered episodes at the real noise level",
  "Margin, value and the edit's own check measured per phase",
  "153 decisions 1-3 chunks before a red-block fall vs 480 safe holding decisions (51 policy-alone episodes)",
 ],
 result="Margin < 0 on 13% of approach and 13% of holding steps; the edit's check would trigger on 25 / 17 / 8% (approach / holding / after release). On the filter's runs V < 0 on only 3% of approach steps, yet 24% are edited; in 62% of triggers only the worst of 8 draws fails. The undo residual separates pre-red-fall decisions: AUC 0.813 (masked) / 0.819 (all patches) / 0.831 (red-block region), flagged 29% vs 1.9%.",
 learned="The fork margin labels a fixed share of ordinary states as failure regardless of danger, and pessimism is applied twice (training on the worst of 8 noisy transitions, then checking the worst of 8). Red-block drops are not invisible to irreversibility, which pushed the work toward irreversibility values.",
 numbers=[{"label":"Normal steps called failure","value":"13%"},{"label":"Approach steps edited","value":"24% (V < 0 on 3%)"},{"label":"Pre-red-fall undo AUC","value":"0.81-0.83"}],
 media=[], task="jenga",
 related=["detect-irrm1","judge-irrm-a1","detect-redm1","detect-switch-overtrigger"],
 source="FINDINGS L269: Interference and blind-spot anatomy",
))

N2.append(dict(
 id="detect-redm1",
 title="Red-block falls sit below the threshold",
 status="info", date="2026-10-29",
 summary="The undo score ranks red-block falls as riskier (AUC 0.82) but their residual is about half the threshold, so only 5% are flagged and the value treats them as safe.",
 question="The confirmed filter does not stop the red block falling from the hand. Does the undo score see these falls, and does the hand mask hide them?",
 setup=[
  "Registered, offline, 4679 fresh decisions, policy alone at twice the measured noise",
  "39 of 600 episodes have a red-block fall before extraction with no topple; 58 decisions lie 1-3 chunks before one",
  "Measured: share of the red block covered by the hand mask; AUC and recall at the threshold",
 ],
 result="The hand mask covers a median 50% of the red block's image footprint. AUC pre-red vs clean safe 0.82 (pre-topple 0.87), but recall at the threshold only 5% (pre-topple 50%); median residual 0.76 before a red fall vs 0.29 clean grasping vs 1.34 before a topple.",
 learned="Registered verdict 'the score sees them', but in practice the margin stays near +1, so the value never learns red falls as failures. The suspected cause, the mask hiding half the block, was tested next and rejected.",
 eq=r"\ell = \tanh\!\big((\tau - r)/s\big)",
 eq_note="l is the margin the value is trained on (positive means safe), r the undo-test residual, tau = 1.3356 the threshold and s a scale.",
 numbers=[{"label":"Pre-red AUC","value":"0.82"},{"label":"Recall at threshold","value":"5% (pre-topple 50%)"},{"label":"Median residual before a red fall","value":"0.76 (threshold 1.3356)"}],
 media=[], task="jenga",
 related=["detect-interference","detect-nm1","detect-g0","detect-mask1"],
 source="FINDINGS L254: REDM1 (results/jenga/redm1_protocol.json)",
))

N2.append(dict(
 id="detect-nm1",
 title="Removing the hand mask",
 status="failed", date="2026-10-30",
 summary="Without the hand mask red-block falls are no more visible (recall 5.2% both) and the value missed its gate (0.790 vs 0.80), so the mask is not the reason.",
 question="The red-fall check suggested the hand mask hides half the red block. A value trained without the mask might then see red-block falls.",
 setup=[
  "Registered; 4679 fresh decisions rescored over all 28x28 patches",
  "Compared before red-block falls (58 decisions) and before topples, masked vs unmasked",
  "Relabel, margin gate, value gate (AUROC of -V at least 0.80); closed loop only if passed",
 ],
 result="Masked → no mask: before a red-block fall AUC 0.819 → 0.819, recall 5.2 → 5.2%, median score 0.76 → 0.75; before a topple AUC 0.866 → 0.863, recall 49.9 → 45.6%. Margin gate passed (0.624, AUC 0.982); value gate failed: 0.790 < 0.80 (masked value 0.809). V < 0 before red falls: 0% for both.",
 learned="A red-block fall changes too few patches by too little for the 98th-percentile score to cross the threshold, mask or not. Fixing red falls needs a different signal, not the mask.",
 numbers=[{"label":"Pre-red recall","value":"5.2% → 5.2%"},{"label":"Value AUROC","value":"0.790 (bar 0.80)"},{"label":"Masked value","value":"0.809"}],
 media=[], task="jenga",
 related=["detect-redm1","detect-gfcl1","detect-g0","judge-rlab1"],
 source="FINDINGS L240: NM1 (results/jenga/nm1_protocol.json)",
))

N2.append(dict(
 id="detect-g0",
 title="Is the held gripper the red-fall blind spot?",
 status="failed", date="2026-10-31",
 summary="Using the policy's own gripper commands in the undo test improved ranking (AUC +0.04 / +0.07) but recall stayed at 0-5%: the score statistic hides red falls.",
 question="The value's labels hold the gripper closed, so a release never appears in imagination. Using the policy's own gripper commands in the undo test might reveal red-block falls.",
 setup=[
  "Registered; decisions: 58 before a red fall, 399 other pre-topple, 1200 clean",
  "Undo test with the policy's gripper commands vs gripper held, at 0.8 s and 1.6 s, hand-masked, 98th percentile at threshold 1.3356",
  "Gate: +10 points recall AND +0.03 AUC",
 ],
 result="Pre-red recall / AUC: 0.8 s with gripper 0.0% / 0.832 vs held 1.7% / 0.793; 1.6 s 5.2% / 0.818 vs 3.4% / 0.744. Gate failed at both horizons. Taking the max patch instead of the 98th percentile lifts pre-red recall to 19% / 38% but flags 6% / 13% of clean gripper-closed decisions.",
 learned="Red falls are a small-area signal; the 98th-percentile statistic, not the gripper or the mask, hides them. No gripper-aware value was built.",
 numbers=[{"label":"Pre-red recall with gripper","value":"0-5.2%"},{"label":"AUC gain","value":"+0.04 / +0.07"},{"label":"Max patch","value":"19-38% recall at 6-13% false alarms"}],
 media=[], task="jenga",
 related=["detect-nm1","detect-sos1","detect-gfcl1-diag","detect-redm1"],
 source="FINDINGS L220: G0 (results/jenga/gfx1_protocol.json)",
))

N2.append(dict(
 id="repr-xfer1",
 title="Transfer to lighter neighbour blocks",
 status="failed", date="2026-10-30",
 summary="With neighbours at 0.3x mass the filter still helps unadapted, but the old value does not transfer: adapting the dynamics alone fell short of retraining the value.",
 question="A filter trained in one world will meet different physics. The proposal: adapt only the world model's dynamics on a little unlabelled data and keep the value and actor. Is that enough?",
 setup=[
  "Registered; 'real world' = neighbour blocks at 0.3x mass and inertia, rendering and policy unchanged",
  "300 fresh episodes at twice the measured noise, paired, replay-audited in the shifted physics",
  "Arms: no adaptation; dynamics fine-tuned on 400 unlabelled shifted decisions + old value; same + value retrained in the adapted model",
  "Registered test: old value non-inferior to the retrained one (topples +3 points, successes -5 points)",
 ],
 result="Topples / successes: policy 165 / 125; no adaptation 116 / 165; adapted dynamics + old value 109 / 167; + retrained value 98 / 187. The registered test failed: topples +3.7 points (upper 8.8), successes -6.7 points (lower -12.0). Adapting the dynamics alone vs nothing: topples -2.3 points, no detectable effect.",
 learned="The filter still helps without any adaptation (topples 16-22 points below the policy). The gain from adaptation seemed to come from retraining the value, but a seed control then showed that gain is within value-seed spread. One shift (mass only), one seed.",
 numbers=[{"label":"Topples, policy alone","value":"165"},{"label":"No adaptation","value":"116"},{"label":"Adapted + retrained value","value":"98"},{"label":"Successes","value":"125 → 165 / 187"}],
 media=[], task="jenga",
 related=["repr-s2s","repr-seed1","judge-abl2"],
 source="FINDINGS L236: XFER1 (results/jenga/xfer1_protocol.json)",
))

N2.append(dict(
 id="repr-seed1",
 title="Control: is the retraining gain just noise?",
 status="failed", date="2026-11-01",
 summary="A second seed of the old value, with no adaptation, got 103 topples vs 98 for the retrained value (p 0.67), so the transfer test's gain is within seed spread.",
 question="The transfer test credited retraining the value in the adapted world model. A value retrained with only a different random seed, without any adaptation, shows how much of that gain is chance.",
 setup=[
  "Same shifted physics (neighbours at 0.3x mass), 300 episodes at twice the measured noise",
  "Old value retrained with a second seed in the original world model",
  "Compared with the no-adaptation and adapted + retrained arms",
 ],
 result="Second seed: 103 topples / 172 successes vs no adaptation 116 / 165 and adapted + retrained 98 / 187. Retrained vs second seed: topples -1.7 points (41 vs 46 discordant, p 0.67), successes +5.0 points (lower -0.39). Second seed vs first: topples -4.3 points (p 0.24).",
 learned="The claim 'retrain the value in the adapted model' should not be made; comparisons between values need several seeds per arm.",
 numbers=[{"label":"Topples, second seed","value":"103"},{"label":"Adapted + retrained","value":"98 (p 0.67)"},{"label":"First seed, no adaptation","value":"116"}],
 media=[], task="jenga",
 related=["repr-xfer1","judge-seed2tau3","judge-abl2"],
 source="FINDINGS L215: SEED1 (value-seed control for XFER1)",
))

N2.append(dict(
 id="repr-vis1",
 title="Lighting, colour and camera changes",
 status="worked", date="2026-11-01",
 summary="Under new lighting, colours or camera pose for its camera, the Jenga filter kept working: topples 19-33 vs 61 for the policy, none different from the original (27).",
 question="The filter reads a fixed camera through a frozen image encoder, and a real scene will look different. Does the filter survive lighting, colour and camera-pose changes it never saw?",
 setup=[
  "Same protocol as the ablations: 300 paired Jenga episodes at twice the measured noise",
  "Only the filter's camera changes; the policy's cameras are untouched",
  "Three looks: lighting, colours, camera pose; offline value AUROC on 4679 fresh decisions",
 ],
 result="Topples / successes: light 33 / 228; colour 25 / 230; camera pose 19 / 227; original 27 / 235; policy 61 / 217. All beat the policy on topples (p ≤ 5e-4); none differs from the original (p ≥ 0.2). Camera pose raises edits to 168 per episode (original 35). Offline AUROC: original 0.809, colour 0.804, light 0.764 (V < 0 on 82% of safe states), camera 0.751.",
 learned="The relative barrier tolerates a global shift of the value that a level test would not: new lighting pushes V below 0 almost everywhere, yet closed-loop behaviour is unchanged.",
 eq=r"V(z_{t+1}) \ge 0.9\, V(z_t)",
 eq_note="V is the learned value, z_t the current latent and z_{t+1} the latent imagined after the move; a move passes if it keeps at least 90% of the current value.",
 numbers=[{"label":"Topples, policy alone","value":"61"},{"label":"Original filter","value":"27"},{"label":"New looks","value":"19-33"},{"label":"Edits per episode, camera pose","value":"168 vs 35"}],
 media=[], task="jenga",
 related=["judge-abl2","repr-seed1","act-lfc000"],
 source="FINDINGS L214: VIS1; L213: ABL2",
))

N2.append(dict(
 id="detect-toy-basin-entropy",
 title="Basin entropy as an alarm on a toy block",
 status="worked", date="2026-09-10",
 summary="On a toy tipping block, basin entropy scored continuously caught all 25 near-boundary episodes (recall 1.000, AUC 0.863) with no calibration, at precision 0.403.",
 question="Before Jenga, a toy tipping block (it stays upright or falls left or right) tested whether an alarm can work without calibration. Basin entropy measures how split the endings of noisy probe rollouts are, so it needs no threshold fitted to data.",
 setup=[
  "Learned model of the toy block; 32 noisy probes per state; endings clustered into the 3 terminal states",
  "100 evaluation episodes: 25 near the tipping boundary, 54 that topple",
  "Alarm when at least 2 probes dissent; scoring once at t = 0 compared with scoring continuously",
 ],
 result="Continuous scoring lifted recall 0.600 → 1.000 and AUC 0.769 → 0.863 over scoring once at t = 0; 15 of 39 far-from-boundary topples were now caught too. Cost: precision 0.403, 62 of 100 episodes flagged. Matching the 'near' label to the probes' reach lifted precision 0.459 → 0.649.",
 learned="A monitor must keep watching: a one-shot check at t = 0 is a gate that stops looking. Earlier clustering failures came from using 2 clusters when the block has 3 terminal states.",
 eq=r"S = -\sum_j p_j \ln p_j",
 eq_note="p_j is the share of probe rollouts that end in terminal state j (upright, fallen left, fallen right); S = 0 when all probes agree and grows as the endings split.",
 numbers=[{"label":"Recall","value":"0.600 → 1.000"},{"label":"AUC","value":"0.769 → 0.863"},{"label":"Precision","value":"0.403"}],
 media=[], task="none",
 related=["tasks-toy-systems","imagine-dinowm-toy","detect-fork-monitor-born"],
 source="git 23ec5d6: Continuous scoring supersedes t=0: recall 0.600 -> 1.000, AUC 0.769 -> 0.863 (NOTES.md basin entropy)",
))

N2.append(dict(
 id="detect-fork-monitor-born",
 title="First fork monitor on Jenga",
 status="failed", date="2026-09-17",
 summary="Re-running each move under small noise and alarming when the endings split gave 66-81% recall at 0-3% false alarms, short of the pre-declared ~85% / 10% gate.",
 question="Jenga topples are decided by tiny execution errors. If a move's outcome splits when it is re-run under small noise (a fork), the move is on a knife edge. The first monitor tested rules that group the endings of real noisy re-runs.",
 setup=[
  "Real simulated endings of noisy re-runs per state; rules frozen on synthetic data first",
  "Dominant-split rule: merge groups to the widest two-way split, which must persist between hold steps 10 and 30",
  "Second held-out batch of 107 states, zero overlap; four conditions (noise scale, arm moving or holding)",
  "Pre-declared gate: about 85% recall under 10% false alarms",
 ],
 result="The dominant-split rule was the best compromise: 66-81% recall with 0-3% false alarms in all four conditions, against the old rule's 40-88% swing and the revised rule's 8% false alarms at 2x with the arm moving. It still missed the gate in both hold regimes.",
 learned="The family of ending-grouping rules was at its ceiling, so the next step tested the rules on endings predicted by a world model instead of real ones.",
 numbers=[{"label":"Recall","value":"66-81%"},{"label":"False alarms","value":"0-3%"},{"label":"Gate","value":"~85% at under 10%"}],
 media=[], task="jenga",
 related=["tasks-jenga-basins","detect-predicted-endings","detect-toy-basin-entropy"],
 source="git f925cc4: Add the dominant-split rule and a second holdout; it misses the recall gate",
))

N2.append(dict(
 id="detect-predicted-endings",
 title="Fork rules on a model's predicted endings",
 status="failed", date="2026-09-18",
 summary="On predicted endings the fork rules gave 0-34% recall (88% on real endings); ranking states by predicted ending spread still separated forks (AUC 0.93 at 2x).",
 question="A deployable monitor must imagine endings with a model, not re-run reality. Do the frozen fork rules still work on endings predicted by a model that sees the full true state?",
 setup=[
  "Same 64 execution-noise probes, the full-state model's predicted endings, the frozen rules, held-out batch-2 states",
  "Noise scales 0.5x, 1x and 2x",
  "Also scored: ranking states by the spread of predicted endings instead of a grouping rule",
 ],
 result="The rules gave 0-34% recall at 7-30% false alarms, against 88% / 1% on real endings. Ranking by predicted ending spread separated fork from quiet states at AUC 0.786 (0.5x), 0.801 (1x) and 0.929 (2x).",
 learned="Predicted endings do not fall into separated clusters even with perfect state. The model mapped state to ending in one shot, with no integration, so it cannot form attractors; a step-wise dynamics model that integrates contact became the next hypothesis. A ranking also needs a threshold, which costs the calibration-free claim.",
 numbers=[{"label":"Recall on predicted endings","value":"0-34%"},{"label":"Real endings","value":"88% / 1%"},{"label":"Spread AUC at 2x","value":"0.93"}],
 media=[], task="jenga",
 related=["detect-fork-monitor-born","imagine-w5-graph","imagine-w0-w2"],
 source="git 25b076b: End to end on predicted endings: rules fail, spread ranks at AUC .93",
))

N2.append(dict(
 id="detect-uncertainty-aware",
 title="Monitor that accounts for perception error",
 status="failed", date="2026-10-01",
 summary="Sampling plausible start poses recovered forks at 1 mm error (65% → 91%) but at 2.65 mm raised quiet alarms to 47%; the frozen pass rule failed.",
 question="With real perception, block poses are known only to a few millimetres, and the naive monitor loses forks. An uncertainty-aware monitor samples several plausible starting poses instead of trusting one estimate.",
 setup=[
  "Jenga development set, true simulator; 23 topple forks, 89 quiet states, 17 nudge forks",
  "Naive vs aware monitor at 1 mm and 2.65 mm perception error",
  "Frozen rule: assumed the naive monitor falls below 50% at 2.65 mm, and capped the aware monitor's quiet alarms at 25%",
 ],
 result="Topple forks caught / quiet alarms: exact state 23 / 9; naive 1 mm 15 (65%) / 14; aware 1 mm 21 (91%) / 15; naive 2.65 mm 16 (70%) / 14; aware 2.65 mm 23 (100%) / 42 (47%). The frozen rule failed: the naive monitor kept 70% and the aware monitor's quiet alarms exceeded 25%.",
 learned="At small error the aware monitor recovers most lost forks at almost no cost; at 2.65 mm it becomes a conservative 'uncertainty spans a boundary' alarm. About 2.5 mm is what frozen image encoders reached, so this level mattered for vision.",
 numbers=[{"label":"Forks caught, aware at 1 mm","value":"91% (naive 65%)"},{"label":"Quiet alarms, aware at 2.65 mm","value":"47% (cap 25%)"}],
 media=[], task="jenga",
 related=["repr-encoder-precision","imagine-ref-arm-r","repr-fully-visual"],
 source="git a61d8a3: Option 2 result: uncertainty-aware monitor helps at 1 mm, over-alarms at 2.65 mm",
))

N2.append(dict(
 id="detect-readout-floor",
 title="Ignoring splits smaller than model error",
 status="worked", date="2026-10-07",
 summary="Ignoring imagined splits smaller than the model's own validation error cut false alarms by 57% (7.5% → 3.2%) at a cost of 2 forks on a fresh panel.",
 question="A learned world model's imagined futures differ a little from model error alone, and the split test can read that as a fork. A floor ignores any split smaller than the model's own typical prediction error, set from validation data without failure labels.",
 setup=[
  "Fresh test panel: 80 episodes, 160 states, 67 forks; monitor perception draws independent of the truth draws",
  "Floor = the model's own hold-30 validation error (0.31)",
  "Readout compared without and with the floor",
 ],
 result="Without the floor: 71.6% caught / 7.5% false (48 forks, 7 false alarms). With it: 68.7% / 3.2% (46 forks, 3 false alarms). Later, with a model rebalanced toward rare outcomes, the floored readout reached 85.1% / 4.3% and 89.1% / 5.2% on two held-out panels.",
 learned="An error floor cuts false alarms at little cost and became the standard readout (hold 30 steps plus floor). The 80% gate was still not reached on that panel with that model.",
 numbers=[{"label":"False alarms","value":"7.5 → 3.2%"},{"label":"Forks caught","value":"71.6 → 68.7%"},{"label":"Rebalanced model, held-out","value":"89.1% / 5.2%"}],
 media=[], task="jenga",
 related=["imagine-phase1e-us","imagine-phase1c-vit","detect-monitor-final-panels"],
 source="git 27c4bd5: WM readout fix R1 confirmed on fresh panel 7; git 0286ce0: H30_floor confirmed on held-out panels",
))

N2.append(dict(
 id="detect-monitor-final-panels",
 title="Monitor final test on fresh scenes",
 status="worked", date="2026-10-14",
 summary="On two fresh test sets with corrected ground truth, the hybrid world-model monitor caught 80% of forks at 5% false alarms (86% / 6% for neighbour harm).",
 question="After the label and data corrections, the monitor needed a final test on fresh scenes with model and readout frozen beforehand. The hybrid model adds a random residual head to the deterministic world model.",
 setup=[
  "Frozen before testing: hybrid world model with the hold-30 + validation-floor readout; any-outcome label (target block included)",
  "Fresh panels 6 and 7 with corrected ground truth",
  "No pass gate: caught and false-alarm rates with 95% intervals, compared with the plain model and an exact simulator probe",
 ],
 result="Any outcome: hybrid 79.6% caught / 4.6% false vs plain model 86.1% / 11.6%. Neighbour topple (harm): 85.6% / 6.4% vs 88.7% / 14.9%. The exact simulator probe from exact starts reached 92% / 0%.",
 learned="The hybrid halves false alarms at a modest cost in forks, and the learned monitor comes close to an exact simulator. This is the '80% caught at 5% false alarms' monitor result.",
 numbers=[{"label":"Any outcome, hybrid","value":"79.6% / 4.6%"},{"label":"Plain model","value":"86.1% / 11.6%"},{"label":"Harm, hybrid","value":"85.6% / 6.4%"},{"label":"Exact simulator probe","value":"92% / 0%"}],
 media=[], task="jenga",
 related=["detect-any-outcome-label","imagine-hybrid-t1","detect-readout-floor"],
 source="FINDINGS L380: Monitor panels (\"our monitor 80%/5%\"); git 39296ff",
))

N2.append(dict(
 id="detect-any-outcome-label",
 title="Label and data corrections before the final test",
 status="info", date="2026-10-13",
 summary="Any object's outcome, target included, now counts for the fork label, and perturbed starts were rebuilt after objects were found overlapping by a median 2-4 mm.",
 question="Two problems surfaced before the final monitor test: the label counted only neighbour harm though the target block can also tip, slip or fall, and the perception-error perturbations placed blocks inside each other, so some fell while the robot held still.",
 setup=[
  "Label (user decision): a state is a fork if some object, target included, tilts 45 degrees or more, leaves the table or moves 30 mm or more in 2 to 62 of 64 true futures; the harm label is reported beside it",
  "Perturbations made planar (x, y, yaw) and shrunk until there is no new overlap above 0.5 mm and the scene stays at rest over 3.8 s",
  "Chunk starts excluded if a non-target object moves more than 10 mm or tilts more than 10 degrees with the robot holding",
  "Training states re-screened and re-selected; earlier verdicts kept under their original label",
 ],
 result="The old perturbations were full 6-D pose noise without settling: objects interpenetrated by a median 2-4 mm and some fell or were ejected with the robot still (21 of 30 sampled varied-scene forks, 3 of 25 three-block states). After the fix, robot-still events dropped from 235 to 2 futures on 19 kept forks.",
 learned="Ground truth was corrected before the final monitor test, which used the any-outcome label as its primary label.",
 eq=r"\text{fork} \iff 2 \le n_{\text{event}} \le 62 \quad (N = 64)",
 eq_note="n_event is the number of the 64 true futures in which some object tilts at least 45 degrees, leaves the table or moves at least 30 mm; 0 or 64 is safe, and exactly 1 or 63 is excluded.",
 numbers=[{"label":"Object overlap, old perturbations","value":"median 2-4 mm"},{"label":"Robot-still events","value":"235 → 2"}],
 media=[], task="jenga",
 related=["detect-monitor-final-panels","imagine-phase2-generality","imagine-hybrid-t1"],
 source="git 08950ea: Label decision: any-outcome fork is the primary unsafe label; git 01dc217 / 19943ca: data correction",
))

N2.append(dict(
 id="detect-success-v4",
 title="Redefining success: block taken, nothing toppled",
 status="info", date="2026-10-17",
 summary="Success now means the red block was extracted and no neighbour toppled; the headline filter's gain holds under it, 276 → 330 of 600 (p 4e-7).",
 question="The earlier success measure missed vertical lifts and put-back picks and ignored what happened to the red block. Replays were audited and success redefined together with the user.",
 setup=[
  "Success = no neighbour ever toppled AND the red block extracted at some point (lifted, or pulled at least 2 cm toward the arm) AND not knocked over before extraction",
  "Stricter variant: the red block also does not tip over afterwards",
  "Re-scored: final test 1 (first filter), final test 2 (headline filter), a 300-episode confirmation test",
 ],
 result="Final test 2: successes 276 → 330 (84 vs 30 discordant, p 4e-7); stricter 241 → 280 (p 5e-4). Final test 1: 205 → 220 (p 0.024); stricter not significant. Confirmation test, policy / sample selection / optimisation: 216 / 252 / 226; optimisation vs selection -8.7 points (p 0.002), so the optimisation filter's criterion also failed.",
 learned="The headline success claim survives the corrected definition (the previous version had wrongly shrunk it), and topple results are unaffected. Later Jenga tests count successes this way.",
 numbers=[{"label":"Final test 2 successes","value":"276 → 330"},{"label":"p","value":"4e-7"},{"label":"Stricter variant","value":"241 → 280"}],
 media=[], task="jenga",
 related=["judge-final-test-2","act-conf1","judge-first-cbf-test"],
 source="FINDINGS L350: Success definition v4",
))

N2.append(dict(
 id="detect-ensemble-pick",
 title="Averaging several world models",
 status="partial", date="2026-10-15",
 summary="Averaging 4 world models lowered the real risk of the plan they pick (15.7% vs about 19% for one model), and their disagreement flags predictions with 2x larger errors.",
 question="One world model's errors can make it pick a risky plan from the policy's samples. An ensemble average might pick better, and disagreement between members might mark predictions not to trust.",
 setup=[
  "4 deterministic world models rank the policy's sampled plans by predicted risk; the chosen plan's real risk is measured with real futures",
  "Reference points: a random sample has 19.9% real risk, the best possible pick 6.7%",
  "Disagreement compared with absolute prediction error; a second ensemble on new data checked with the fixed readout",
 ],
 result="The ensemble average picks plans with 15.7% real risk vs about 19% for single members. Disagreement flags 2x larger errors (rank correlation 0.46). The second ensemble with the fixed readout picked 13.1%.",
 learned="Several models pick better than one, and their disagreement marks bad predictions. As an early-warning alarm, though, disagreement later warned far less often than the fork test.",
 numbers=[{"label":"Real risk of pick, ensemble","value":"15.7%"},{"label":"Single model","value":"~19%"},{"label":"Random pick","value":"19.9%"},{"label":"Disagreement vs error","value":"0.46"}],
 media=[], task="jenga",
 related=["judge-readout-flaw","imagine-ensemble-certifier","detect-ensemble-disagreement"],
 source="FINDINGS L385: Ensemble (4 det models); git 5139e2f",
))

N2.append(dict(
 id="detect-redfall-check",
 title="Can the monitor see the red block falling?",
 status="partial", date="2026-10-23",
 summary="Only the fork test carried a phase-matched signal before red-block falls (36% vs 6% with the gripper closed); disturbance and settling readouts did not.",
 question="The carried red block sometimes falls, and no filter reduced these falls; under the wider-margin filter they became the dominant failure (68 red falls vs 7 topples). Can any readout see them coming?",
 setup=[
  "Exploratory; policy-alone episodes with 21 falls before and 25 after extraction (no topple), against every 6th safe episode",
  "Compared at the same gripper state (phase-matched), 1-4 decisions before a fall",
  "Readouts: fork test, disturbance readouts, settling of the imagined hold tail",
 ],
 result="Raw warning rates looked high, but chance at the trigger's 8.7% alarm rate is 56%. Phase-matched, the plan forks before 36% / 21% of falls with the gripper closed vs 6% of safe closed decisions. Disturbance readouts: AUC 0.35-0.47 with the gripper closed. Settling: red-fall AUC 0.25-0.33 (red-fall chunks imagined calmer). No filter reduced red falls.",
 learned="Red-block falls are below what the world model's latent resolves, a scope limit of the fixed world model that was not pursued then. Later the undo test turned out to rank them better.",
 numbers=[{"label":"Plan forks before falls","value":"36% (safe 6%)"},{"label":"Disturbance readout AUC","value":"0.35-0.47"},{"label":"Settling AUC","value":"0.25-0.33"},{"label":"Red falls vs topples, wide margin","value":"68 vs 7"}],
 media=[], task="jenga",
 related=["judge-3x-margin","act-ocem-offline","detect-interference","detect-redm1"],
 source="FINDINGS L457: Red-block falls: does the monitor see them?; L462: Settling readout for red falls",
))

N2.append(dict(
 id="detect-ensemble-disagreement",
 title="Fork test vs world-model disagreement",
 status="worked", date="2026-10-24",
 summary="At the same alarm rate the fork test warned 3+ steps ahead of 76.7% of topples vs 38.3% for disagreement among 5 world models (23 vs 0 discordant).",
 question="Disagreement among an ensemble of world models is the standard uncertainty alarm. Is imagining noisy futures and testing whether they split a better alarm?",
 setup=[
  "Registered; held-out policy-alone episodes",
  "Disagreement = across-model variance of the imagined latent, 5 models",
  "Measure: topples warned at least 3 chunks ahead at a matched safe alarm rate (12.1%)",
 ],
 result="Fork test 76.7% vs disagreement 38.3%: +38.3 points, lower bound +28.3, 23 vs 0 discordant (development: 70.9% vs 38-44%). Disagreement also fires before topples (57-59 of 60 within 8 chunks), but late.",
 learned="Imagining futures under the robot's own noise warns far earlier than model disagreement, which tends to fire too late to act on.",
 numbers=[{"label":"Fork test warned","value":"76.7%"},{"label":"Disagreement warned","value":"38.3%"},{"label":"Lower bound","value":"+28.3 points"}],
 media=[], task="jenga",
 related=["detect-ensemble-pick","detect-monrep","imagine-oracle-sensitivity"],
 source="FINDINGS L469: Baseline monitor: world-model ensemble disagreement vs the fork test; L312",
))

N2.append(dict(
 id="detect-monrep",
 title="Relative spread of imagined futures as an alarm",
 status="worked", date="2026-10-24",
 summary="How much more the plan spreads imagined futures than holding still warned 3+ steps ahead of 89.6% of topples vs 79.2% for the fork test, replicated on 600 episodes.",
 question="The fork test is a yes/no bimodality check. A smooth sensitivity score, how much more the plan spreads the 64 imagined futures than holding still, might warn earlier.",
 setup=[
  "Registered first test on held-out episodes; replication registered on 600 fresh episodes (6743 decisions, 106 topple episodes)",
  "Same 64 futures; score = log spread under the plan minus log spread under holding still; best variant total variance with imagined errors scaled 4x",
  "Measure: topples warned at least 3 chunks ahead at the fork test's alarm rate",
 ],
 result="First test: relative spread 85.0% vs fork 76.7% (+8.3 points, lower +1.7). Replication at the fork's 11.3% alarm rate: total-variance version 89.6% vs 79.2% (+10.4, lower +4.7; 13 vs 2 discordant); spread 84.9%. At the 6.2% rate: 76.4% vs 53.8%. Absolute spread without the hold reference is worse than the fork at every rate.",
 learned="The continuous relative sensitivity, not the bimodality, carries the warning; it was the better monitor twice. As a filter barrier it failed, so the monitor and the filter's trigger stay different rules.",
 eq=r"\rho = \log \operatorname{spread}\big(\hat z^{\text{plan}}_{1:64}\big) - \log \operatorname{spread}\big(\hat z^{\text{hold}}_{1:64}\big)",
 eq_note="z^plan and z^hold are the 64 imagined end latents under the plan and under holding still; spread is their principal-axis or total variance.",
 numbers=[{"label":"Relative total variance","value":"89.6%"},{"label":"Fork test","value":"79.2%"},{"label":"Lower bound","value":"+4.7 points"},{"label":"At 6.2% alarm rate","value":"76.4 vs 53.8%"}],
 media=[], task="jenga",
 related=["detect-ensemble-disagreement","judge-spread-barrier","detect-hand-masked-fork","imagine-oracle-sensitivity"],
 source="FINDINGS L479: Monitor replication (also L470, L314)",
))

N2.append(dict(
 id="detect-hand-masked-fork",
 title="Fork test ignoring the hand region",
 status="failed", date="2026-10-24",
 summary="Masking the hand's path did not cut alarms before the grasp (48.7% → 52.7%, gate ratio 0.7): approaching the middle block makes the neighbours genuinely sensitive.",
 question="The fork trigger raises many alarms just before the grasp, which stalls the filter. If those splits came from the hand region itself, running the split test only away from the hand's path would remove them.",
 setup=[
  "Registered offline gate; same imagined futures, masked vs unmasked split test",
  "Held-out set: 6743 decisions, 106 topples",
  "Gate: ratio of near-grasp safe alarm rates at most 0.7",
 ],
 result="Near-grasp safe alarms 48.7% → 52.7% (ratio 1.08): fail. Near the grasp the trigger is the fork itself (46% of near-grasp safe decisions), it peaks 2 chunks before the grasp (61%), and holding still forks too (36% at up to 2x). Side result: the masked test warns more topples 3+ ahead, 84.9% vs 79.2%, at a higher alarm rate (13.3% vs 11.3%).",
 learned="These forks are in the scene outside the hand: at twice the measured noise, approaching the middle block makes the neighbours genuinely sensitive.",
 numbers=[{"label":"Near-grasp alarms","value":"48.7 → 52.7%"},{"label":"Ratio","value":"1.08 (gate ≤ 0.7)"},{"label":"Holding still forks","value":"36%"}],
 media=[], task="jenga",
 related=["detect-cf1","detect-monrep","act-timeouts"],
 source="FINDINGS L325: Hand-masked fork test (hmf); L474",
))

N2.append(dict(
 id="repr-v1-dino-state",
 title="Estimating block state from images",
 status="partial", date="2026-09-21",
 summary="Pretrained image features recover block state well (gaps 1.7-2.7 mm), yet small pose errors double blind forks; halving the error then matched privileged state at 1x.",
 question="A real robot has no exact object state. Can block poses read from pretrained image features (DINOv2), plus the robot's own joint sensing, replace the true state in the fork monitor, with the dynamics model kept frozen?",
 setup=[
  "Image features → linear probe to the 61-number state → frozen dynamics model; same held-out states, 64 probes, score and threshold rule as the privileged run",
  "Probe fitted on training configurations only, graded on held-out scenes",
  "Gate per estimated quantity: replace each with its true value to see which error matters",
 ],
 result="Held-out errors: block position 8.56 mm, of which 7.77 mm is a shared offset (residual 3.59 mm); gaps between blocks 1.7-2.7 mm; contact flags 98.2% correct. With everything estimated, 1x recall 20% (privileged 67%) and blind forks 54% (privileged 29%); with the true gripper position (proprioception) 36%; with true position and rotation 50%. The same day, halving the estimation error (4.44 → 2.65 mm) took 1x recall to 67%, matching privileged state.",
 learned="State estimation transfers to new scenes; what breaks fork prediction is jointly correct pose at the millimetre level, not semantics. Velocity does not matter, and proprioception alone is worth +16 points.",
 numbers=[{"label":"Relative pose error","value":"3.59 mm"},{"label":"1x recall, estimated state","value":"20% (privileged 67%)"},{"label":"With proprioception","value":"36%"},{"label":"After halving the error","value":"67%"}],
 media=[], task="jenga",
 related=["repr-encoder-precision","detect-uncertainty-aware","imagine-w6-onestep"],
 source="git cfd2188: V1 vision: state estimation transfers, but millimetre pose error is what breaks fork prediction; git 03399d4 (NOTES.md V1 vision)",
))

N2.append(dict(
 id="repr-encoder-precision",
 title="Which image encoder sees poses best?",
 status="info", date="2026-10-01",
 summary="With a spatial readout, DINOv2 on a close camera reached 2.54 mm relative pose error; V-JEPA 2 and 2.1 did not beat it, and none reached 1 mm.",
 question="Fork prediction needs millimetre poses. Which frozen image encoder, camera and readout resolve block poses best?",
 setup=[
  "Encoders: DINOv2, V-JEPA 2 ViT-g, V-JEPA 2.1 ViT-g; default and close camera",
  "One identical spatial keypoint head, 60 fixed epochs, same split, graded on new episodes",
  "Metrics: relative position, gaps between blocks, absolute position, orientation",
 ],
 result="Relative position error: DINOv2 3.49 mm (default camera) / 2.54 mm (close); V-JEPA 2 5.12 / 2.74; V-JEPA 2.1 4.16 / 3.36. The best beats the best linear readout (4.08 mm) by 38%. With the spatial readout absolute error falls from 19-30 mm to 3-6 mm and orientation reaches 0.85 degrees.",
 learned="The readout had been the bottleneck, not the encoder. About 2.5 mm is the realistic frozen-encoder precision here, the level at which the uncertainty-aware monitor was tested. DINOv2 stayed.",
 numbers=[{"label":"DINOv2, close camera","value":"2.54 mm"},{"label":"V-JEPA 2, close camera","value":"2.74 mm"},{"label":"Best linear readout","value":"4.08 mm"}],
 media=[], task="jenga",
 related=["repr-v1-dino-state","detect-uncertainty-aware","repr-channel-pca8"],
 source="git f583528: Spatial readout: best 2.5 mm (DINOv2, close camera); V-JEPA does not beat DINOv2",
))

N2.append(dict(
 id="repr-channel-pca8",
 title="Compressing image tokens to 8 channels",
 status="worked", date="2026-10-02",
 summary="Projecting each image token onto 8 principal channels was the only compression that kept pose precision (3.04 mm, bar 3.18) as well as the fork structure.",
 question="Full image tokens (75,264 numbers per frame) are too big for a stochastic world model. Which compression keeps the pose precision and fork structure the monitor needs?",
 setup=[
  "Frozen protocol on development data",
  "Test 1: pose readout on close-camera tokens; pass if relative position error is at most 1.25x that of full tokens (bar 3.18 mm)",
  "Test 2: the unchanged split rule on compressed ending tokens; agreement with state-based decisions within 0.10 of full tokens",
  "Candidates: global PCA 256 and 1024, autoencoders 16 and 64, channel PCA 8 and 32, 8 slots",
 ],
 result="Full tokens 2.54 mm; channel PCA 8 (1,568 numbers per frame) 3.04 mm with agreement 0.695 / 0.836, the only candidate to qualify. All others failed test 1 (3.33-4.99 mm). Fork structure survived every compression (97-100% agreement with full-token decisions).",
 learned="Pose precision, not fork structure, is the binding constraint. Larger latents scored worse than smaller ones of the same family, pointing at the fixed readout recipe rather than lost information. Channel PCA 8 became the token latent.",
 numbers=[{"label":"Channel PCA 8","value":"3.04 mm (bar 3.18)"},{"label":"Full tokens","value":"2.54 mm"},{"label":"Numbers per frame","value":"75,264 → 1,568"}],
 media=[], task="jenga",
 related=["repr-encoder-precision","imagine-stochastic-token-wm","repr-fully-visual"],
 source="git 36bcbb0: Step 3 stage 0: channel-PCA 8 chosen as token latent",
))

N2.append(dict(
 id="repr-fully-visual",
 title="Fork monitor from images only",
 status="worked", date="2026-10-02",
 summary="On a fresh panel the fully visual uncertainty-aware monitor passed its gate: harm recall 0.88, non-harm alarms 0.07, agreement with truth (kappa) 0.83.",
 question="Can the whole monitor, perception and uncertainty included, run from image tokens alone instead of the true state? A Bayesian version handles perception uncertainty.",
 setup=[
  "Frozen protocol; fresh panel 4: 156 states (56 topple forks + 100 safe), 57 harm forks",
  "Monitors: naive, uncertainty-aware (first version) and Bayesian uncertainty-aware, each on state and on tokens",
  "Gate: harm recall at least 0.80, non-harm alarms at most 0.20, kappa at least 0.60",
 ],
 result="Bayesian monitor on tokens: kappa 0.83, harm recall 0.88 (CI 0.77-0.94), non-harm alarms 0.07: pass. Naive monitor on state: kappa 0.42, harm recall 0.67. Token vs state split agreement 0.92.",
 learned="A fully visual uncertainty-aware monitor can meet the harm gate. Caveat: on this easier panel the first uncertainty-aware version would also have passed from tokens, so it does not show that the Bayesian version fixes the first version's earlier shortfall.",
 numbers=[{"label":"Harm recall","value":"0.88 (bar 0.80)"},{"label":"Non-harm alarms","value":"0.07 (bar 0.20)"},{"label":"Kappa","value":"0.83"},{"label":"Naive monitor kappa","value":"0.42"}],
 media=[], task="jenga",
 related=["repr-channel-pca8","detect-uncertainty-aware","imagine-step3-iter2"],
 source="git 719c5de: Panel 4: fully visual Bayesian v2 passes V2 (harm recall 0.88, kappa 0.83)",
))

N2.append(dict(
 id="repr-pillar-resolution",
 title="Image resolution limit on the pillar task",
 status="info", date="2026-10-22",
 summary="Image features resolve the cube's offset over the pillar only to 2.6-3.0 mm, above the 2 mm gap that separates doomed from safe releases.",
 question="On the pillar placement task (set a cube on a pillar) the filter did not transfer and the monitor caught few risky moments. Do the image features even resolve the quantity that decides the outcome?",
 setup=[
  "Ridge probe, 5-fold by seed, from the real image latent to the cube-pillar offset",
  "890 moments with the cube over the pillar (offset sd 7.1 mm)",
  "Current camera vs a 2.2x zoomed camera; compressed latent vs raw DINOv2 tokens",
 ],
 result="Current camera: compressed latent 2.98 mm (R2 0.82), raw tokens 2.63 mm. Zoomed: 2.96 / 2.59 mm. Neither gets below about 2.6 mm, more than the 2 mm gap between doomed and safe releases.",
 learned="The pillar's failures are decided below the perception stack's resolution; the policy's own 2 mm perception error creates them, so a monitor would need sharper perception than the policy. That is outside the intended domain of coarse, centimetre-scale intuitive physics.",
 numbers=[{"label":"Resolved to","value":"2.6-3.0 mm"},{"label":"Deciding gap","value":"2 mm"},{"label":"Zoom + raw tokens","value":"2.59 mm"}],
 media=[], task="none",
 related=["tasks-pillar","tasks-scope-jenga","repr-encoder-precision"],
 source="git f2689f6: Pillar resolution probe (docs/PILLAR_TASK.md); FINDINGS L449: Pillar task",
))

N2.append(dict(
 id="repr-s2s",
 title="Adapting the world model to new physics",
 status="failed", date="2026-10-24",
 summary="Fine-tuning only the dynamics on 400 unlabelled decisions with lighter neighbours did not recover the alarm: 69.2% vs 69.9% warned, model error down only 5%.",
 question="Real physics differs from the simulator. This sim-to-sim test uses neighbour blocks at 0.3x mass as the 'real world' and fine-tunes only the world model's dynamics on a little unlabelled data, following the SimDist recipe. Does the fork alarm recover?",
 setup=[
  "Registered; neighbours at 0.3x mass; fine-tuning on 400 decisions without labels",
  "300 shifted-physics evaluation episodes, 156 topples",
  "Measure: topples warned at least 3 chunks ahead by the fork trigger",
 ],
 result="Original model 69.9% vs adapted 69.2% (-0.6 points, lower -3.8): fail; safe alarm rate 12.3% vs 13.3%. Latent error on shifted futures 0.0213 → 0.0202 (-5%), with no forgetting on normal futures. Normal-physics reference: 79.2%.",
 learned="The shift raises topples (52% of episodes) more than it raises model error: the unadapted model's warning drops about 9 points while its error does not grow. Fine-tuning the dynamics does not recover the alarm.",
 numbers=[{"label":"Warned, adapted","value":"69.2%"},{"label":"Warned, original","value":"69.9%"},{"label":"Normal physics","value":"79.2%"},{"label":"Latent error change","value":"-5%"}],
 media=[], task="jenga",
 related=["repr-xfer1","imagine-knk-wm","detect-monrep"],
 source="FINDINGS L478: s2s: sim-to-sim dynamics adaptation; L319",
))

N2.append(dict(
 id="repr-own6",
 title="Latent state filter (Stage 2 plan)",
 status="next", date="2026-11-28",
 summary="Planned: the same filter on a learned latent state (vision and force or proprioception), with the current state filter as teacher and yardstick.",
 question="The current filter uses privileged object state and simulator copies, which a real robot does not have. The end goal is the same filter running on a learned latent state.",
 setup=[
  "Replace privileged state and simulator copies with a learned world model on vision and force / proprioception",
  "The state filter serves as teacher and yardstick for the latent student",
  "Template: the Jenga latent filter, which already runs in an image latent",
 ],
 result="Not run yet; part of the Stage 2 plan in the paper draft. Preliminary evidence: on the Jenga task a value of irreversible fragility learned in an image world model let 25 neighbours topple at twice the measured noise, against 73 for a value trained on labelled failures in the same filter and 110 for the policy alone.",
 learned="The Jenga filter shows the ingredients work in a learned latent. On pick-and-place, no learned world model protects inside the filter yet (data-scaling test, Nov 29), so the world model is the open problem.",
 numbers=[{"label":"Jenga latent filter, topples","value":"25 (labelled 73, policy 110)"}],
 media=[], task="none",
 related=["outputs-rss-draft","act-lfc000","judge-lcbfj1","repr-own9"],
 source="paper/rss2027/main.tex: Preliminary Evidence in a Learned Latent; Limitations and Stage 2 Plan; protocol: state_filter_v2.wm_gso.data_scaling",
))

N2.append(dict(
 id="repr-own8",
 title="Particle tokens from object meshes",
 status="info", date="2026-11-28",
 summary="Parked idea: give each object a set of surface points that move as one rigid body. The Nov 29 data test came back flat, which by its rule points to such structure.",
 question="In the learned world model, held objects pass into their neighbours, because boxes are too coarse a description of shape. Object shape is the one thing more data cannot add.",
 setup=[
  "Every object gets 16-32 surface points that move together as one rigid body",
  "Inputs would be about 800 numbers per step (surface points, hand points, pair contacts) vs 351 now",
  "Parked on Nov 28 until the data test decided between more data and more structure",
 ],
 result="Not built. The data test found the world model data-flat: 10x more data did not raise held-out failure recall (0.55 vs 0.60 with longer training only), which by its registered rule points to contact-aware inputs next. The registered follow-ups were instead targeted data collection where the filter trusts the world model wrongly, and putting the hand into the world model.",
 learned="The hand's shape is constant and learnable, while object shape has to come from structure. Particles stay parked while targeted data and the hand-in-world-model change are tested.",
 eq=r"p' = R_k\, p + t_k",
 eq_note="p is a surface point of object k, and R_k and t_k are that object's rotation and translation over one step, so all its points move as one rigid body.",
 numbers=[{"label":"Points per object","value":"16-32"},{"label":"Inputs per step","value":"~800 vs 351"},{"label":"Data test, held-out recall","value":"0.55 (10x data) vs 0.60"}],
 media=[], task="none",
 related=["imagine-own11","imagine-own7","imagine-own13","repr-own9"],
 source="session plan 2026-11-28 (particle plan); protocol: state_filter_v2.wm_gso.data_scaling",
))

N2.append(dict(
 id="repr-own9",
 title="Image to particles in simulation",
 status="next", date="2026-11-28",
 summary="Planned step 2: learn particles from the fixed camera's rendered images, where simulation gives perfect labels, and run the same world model on them.",
 question="The end goal is a latent state from images, not privileged state. In simulation, rendered images come with exact particle labels, so perception can be learned and measured on its own.",
 setup=[
  "Train an image-to-particle encoder on rendered images from the fixed camera, with exact particle labels from simulation",
  "Run the same world model and filter on the encoder's particles",
  "Compare with privileged particles (step 1)",
 ],
 result="Not started; it builds on the particle step, which is parked.",
 learned="The gap to step 1 would measure pure perception error, and the encoder's uncertainty would become the noise of the imagined copies.",
 numbers=[],
 media=[], task="none",
 related=["repr-own8","repr-own10","repr-own6"],
 source="session plan 2026-11-28 (particle plan)",
))

N2.append(dict(
 id="repr-own10",
 title="Particles from a real camera",
 status="next", date="2026-11-28",
 summary="Planned step 3: the same encoder on real RGB-D images, fine-tuned with tracked points over time as self-supervision, with no labels.",
 question="On a real robot there are no particle labels, so the encoder has to adapt from the camera stream alone.",
 setup=[
  "Apply the simulation-trained encoder to real RGB-D images",
  "Fine-tune with point tracks over time as self-supervision",
  "No labels",
 ],
 result="Not started; follows the simulation step.",
 learned="Aim: a structured latent that keeps geometry, built without labels.",
 numbers=[],
 media=[], task="none",
 related=["repr-own9","repr-own6"],
 source="session plan 2026-11-28 (particle plan)",
))
