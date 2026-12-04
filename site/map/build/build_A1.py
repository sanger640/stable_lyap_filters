CONF = "the confirmed Jenga filter (latent barrier edit with the 0.8 s irreversibility value, 90% barrier)"
N1 = []

N1.append(dict(
 id="detect-pour-camera-blind",
 title="Camera monitor cannot see pour spills",
 status="failed", date="2026-11-08",
 summary="On real rendered futures the camera features separate spilling from safe pours no better than chance (AUROC 0.48), so pouring was stopped.",
 question="Pouring (balls from a held cup into a bowl, no spills) was the third task. Stage 0 showed spills are noise-decided chance events like Jenga topples, so a camera-based world-model monitor should flag risky pours. Its world model failed the gate, and the question was whether the model or the camera was to blame.",
 setup=[
  "World model trained without failure labels on 2,382 states; gate of 40 fresh episodes, 738 states, 62 forks (states where some futures spill and others do not)",
  "Gate bars: AUROC at least 0.70 against real forks, at most 20% of clean pours flagged",
  "Diagnosis: the split test run on real rendered futures (32 simulator copies per full-tilt state), no world model involved",
  "Follow-up variants, each gated on the same real-future check first (AUROC at least 0.80, clean flags at most 20%): side camera, 8 big balls, a light glass that tips",
 ],
 result="The world model reached AUROC 0.61 (bar 0.70) and flagged 27% of clean pours (bar 20%). On real rendered futures the camera latent scored 0.48 and 64x64 grey pixels 0.50. The variants also failed: side camera 0.37, big balls only 2 forks in 583 chunks, tipping glass 0.49 with 29% clean flags. The same check on Jenga catches 97.5% of forks at 3.7% false alarms, so the bar was fair.",
 learned="A spill is 2-5 small balls landing at scattered spots under the arm, occluded or out of the top camera's view, a tiny change next to the ball motion in the bowl. The failure is the scene and camera, not the world model; the real-future check should have run before training. Pouring was stopped and edge pushing came next.",
 numbers=[{"label":"World model AUROC","value":"0.61 (bar 0.70)"},{"label":"Real futures, camera latent","value":"0.48"},{"label":"Side camera","value":"0.37"},{"label":"Same check on Jenga","value":"97.5% caught / 3.7% false"}],
 media=[], task="pour",
 related=["tasks-pour-stage0","repr-mip1","detect-edge-wm-gate","tasks-pour-stage2"],
 source="FINDINGS L136: POUR stage 1 FAIL; diag1; L135: POUR stage 0b",
))

N1.append(dict(
 id="detect-edge-wm-gate",
 title="World-model risk monitor for edge pushing",
 status="worked", date="2026-11-08",
 summary="Scored at the label's own horizon, the world-model monitor caught 96% of forks (AUROC 0.92) while flagging 18.4% of clean pushes (bar 20%).",
 question="After pouring failed, the next task was pushing a box to the table edge without pushing it off. The monitor imagines many noisy futures in a world model trained without failure labels and alarms when they split; the question was whether that world model sees which pushes are on a knife edge.",
 setup=[
  "Stage 0: margin 15 mm; real-future split test checks that the camera can see the forks at all",
  "Stage 1: world model trained on 3000 states without failure labels; fresh gate of 245 decisions, 62 forks",
  "Bars: AUROC at least 0.70 against real forks, at most 20% of clean pushes flagged",
  "Stage 1b (registered after stage 1): the same model scored at the label's 8-command horizon on a fresh gate of 235 decisions, 56 forks",
 ],
 result="Stage 0: 21.6% of chunks fork and the real-future split test flags 96% of them (latent AUROC 0.96). Stage 1 passed the AUROC bar (0.78) but flagged 93% of clean pushes. Stage 1b passed: AUROC 0.92, 96% of forks flagged, 18.4% of clean pushes (bar 20%, narrow). Clean free-space states stayed over-flagged (approach 56%, retreat 70%).",
 learned="Stage 1 failed partly because the model was scored on the 15-command plan while labels used the executed 8 commands plus a hold, and the 20% clean-flag bar sat below the real futures' own 26%. The leftover over-flagging of clean states came back in closed loop, where the filters edited almost every episode and missed their bar.",
 numbers=[{"label":"Stage 1b AUROC","value":"0.92"},{"label":"Forks flagged","value":"96%"},{"label":"Clean pushes flagged","value":"18.4% (bar 20%)"},{"label":"Stage 1 clean pushes flagged","value":"93%"}],
 media=[], task="edge",
 related=["detect-pour-camera-blind","tasks-edge-stage2","detect-amt1","repr-mip1"],
 source="FINDINGS L134: EDGE (push a box to the table edge ...) stage 0 PASS, stage 1 FAIL on W2, stage 1b PASS",
))

N1.append(dict(
 id="repr-mip1",
 title="Does the camera latent carry the failure?",
 status="info", date="2026-11-11",
 summary="A linear probe reads the failure from the latent for Jenga (AUROC 1.00) and edge pushing (1.00) but not for pouring (0.68), matching every closed-loop outcome.",
 question="Tasks had failed in different ways, and it was unclear whether the image latent even contains the failure. A linear probe measures how much of the failure label can be read from the latent, following the paper 'How Well Do Latent World Models Understand Partially Observable Safety Constraints?'.",
 setup=[
  "Registered before running; linear probe from latent to failure label, reported as normalised mutual information and AUROC",
  "Tasks: Jenga (neighbour toppled), edge push (box fell), pour (2 or more balls spilled), kitchen shelving (neighbour moved or damaged)",
  "Two latent sets: sampled latents, and end-of-future latents taken at the same point of every future",
 ],
 result="Normalised information / AUROC on sampled latents: Jenga 0.94 / 1.00, edge push 1.00 / 1.00, pour 0.08 / 0.68. End-of-future latents: edge push 0.77 / 1.00, pour 0.00 / 0.39 (only 6 test positives). Shelving end frames: neighbour moved 0.87 / 0.99; neighbour damaged 0.00 / 0.98 (40 test positives).",
 learned="The pour latent does not carry the spill while the other tasks carry their failure, in line with every closed-loop result. On small sets the normalised value can collapse while the ranking holds, so the AUROC is reported beside it.",
 numbers=[{"label":"Jenga","value":"0.94 / 1.00"},{"label":"Edge push","value":"1.00 / 1.00"},{"label":"Pour","value":"0.08 / 0.68"}],
 media=[], task="pour",
 related=["detect-pour-camera-blind","detect-edge-wm-gate","tasks-oopsie-stage0"],
 source="FINDINGS L122: MIP1 (results/pour/pour_protocol.json mip1_result)",
))

N1.append(dict(
 id="detect-amt1",
 title="Adding the move's own undo margin to the edge filter",
 status="failed", date="2026-11-11",
 summary="Checking the move's own undo margin doubled the edits and caused more box falls (61 vs the expert's 59 at 2x); plain irreversibility alone beat the expert, 42 vs 59.",
 question="The edge-push filters edited almost every episode. The idea was to also check the policy action's own undo margin (does this move by itself change something for good) as a level test in the filter's check, so edits target the risky moves.",
 setup=[
  "Edge push task, fresh seeds: 600 paired episodes at twice the measured execution noise (2x) and 1200 at the real noise (1x)",
  "Arms: scripted expert alone; plain irreversibility value; irreversible fragility value; each with and without the action margin",
  "Bars: the margin arm beats the expert at 2x and at 1x; the margin helps against the same filter without it",
 ],
 result="Box falls at 2x: expert 59; plain irreversibility 42; with action margin 61; irreversible fragility 56; with action margin 89. At 1x: 6; 5; 12; 16; 45. All three bars failed (at 2x the margin arm caused 47 new falls and prevented 45; against the same filter without the margin, 51 new vs 32 prevented). Plain irreversibility without the margin beat the expert at 2x, 42 vs 59 (9 new vs 26 prevented, one-sided p 0.003).",
 learned="The margin flags ordinary pushes and doubles the edits, so it adds falls instead of preventing them. The plain irreversibility filter's gain replicated on fresh seeds (stage 2 had 56 vs 74, p 0.009).",
 numbers=[{"label":"Falls at 2x, expert","value":"59"},{"label":"Plain irreversibility","value":"42"},{"label":"+ action margin","value":"61"},{"label":"Irreversible fragility + margin","value":"89"}],
 media=[], task="edge",
 related=["tasks-edge-stage2","detect-edge-wm-gate","tasks-edge-1x"],
 source="FINDINGS L121: AMT1 FAIL (results/edge/edge_protocol.json amt1_result)",
))

N1.append(dict(
 id="detect-jqd1",
 title="Learned distances as a task-free failure signal",
 status="failed", date="2026-11-11",
 summary="A learned one-way distance finds noise-decided topples (AUROC 0.90) but flags 41% of safe decisions and adds nothing over plain pose distance (0.95).",
 question="A topple cannot be undone, so a learned time-to-reach distance that is one-directional (easy from standing to toppled, impossible back) could define failures without labels. Tested on Jenga with exact object state.",
 setup=[
  "Rule: among 16 noisy copies, score = largest distance from a copy's end state to the typical (medoid) end state",
  "400 held-out decisions, 91 fork positives (2 to 14 of 16 copies topple)",
  "Distances compared: a 2026 learned quasimetric (MQE), a 2024 learned distance (CMD), plain pose distance, symmetrised MQE",
  "Registered checks: AUROC, false alarms at a threshold set without labels, one-directionality, and the second learned distance",
 ],
 result="AUROC against fork truth: MQE 0.90 (pass), CMD 0.54 (fail, overfits), pose distance 0.95, symmetrised MQE 0.93. At the threshold set without labels MQE flags 99% of forks but 41% of non-forks (fail); pose distance 100% / 29%. One-directionality failed: toppled-to-typical was the larger direction in only 11% of toppled copies (fail).",
 learned="The copy rule does find noise-decided topples, but on Jenga the learned distance adds nothing over pose distance. It was trained on task rollouts (396 topple episodes, nothing ever stood back up), which are not play data.",
 eq=r"\text{score} = \max_{k=1,\dots,16} d\big(s_T^{(k)}, \tilde{s}_T\big)",
 eq_note="s_T^(k) is copy k's end state, s~_T the medoid (most typical) end state of the 16 copies, and d the learned or plain pose distance.",
 numbers=[{"label":"Learned distance AUROC","value":"0.90"},{"label":"Pose distance AUROC","value":"0.95"},{"label":"Non-forks flagged","value":"41%"},{"label":"One-way direction holds","value":"11% of toppled copies"}],
 media=[], task="jenga",
 related=["detect-amt1","detect-cf3","repr-mip1"],
 source="FINDINGS L120: JQD1 mostly FAIL (results/jenga/jqd1_protocol.json)",
))

N1.append(dict(
 id="detect-undo-label-chunk",
 title="Undo-test label on the policy's planned move",
 status="partial", date="2026-11-12",
 summary="The simulator undo-test label passed fork AUROC (0.88) and recall (76%), but layout C flagged 18.6% of safe decisions (bar 10%), mostly the carried cylinder spinning.",
 question="On pick-and-place, the filter's training label decides which moves count as dangerous, and the old label flagged up to 97% of safe decisions in some phases. The undo test asks whether doing the policy's planned move and then undoing it leaves some object moved for good, in some but not all noisy copies.",
 setup=[
  "Pick-and-place layouts A-E; offline check against fork truth before any retraining; 1874 gate decisions, 189 forks",
  "Label: planned 8-command chunk in 16 simulator copies; do-then-undo vs hold per copy; an object counts as irreversibly moved if off by more than 1 cm or 10 degrees",
  "Flagged when 2 to 14 of the 16 copies have a moved object",
  "Bars: fork AUROC; at most 10% of safe approach, grasp, lift and carry decisions flagged per layout; fork recall",
 ],
 result="AUROC passed: 0.878 pooled (old label 0.78), per layout 0.77-0.96. Recall passed: 75.7% of forks caught. The safe-flag bar failed in layout C only: 18.6% of safe decisions flagged (A 5.1, B 4.3, D 0.4, E 2.1%; old label up to 97%). In C, 42 of 44 false flags were the carried cylinder ending in a different in-hand pose.",
 learned="A follow-up found the cylinder mostly spins about its own axis or tilts in the hand right at the tolerance; ignoring rotation about its symmetry axis cut C's false flags from 18.6% to 11.8%. The policy's planned chunk, not a shorter step, became the label unit.",
 eq=r"\text{flag} \iff 2 \le \#\{k : \text{some object irreversibly moved in copy } k\} \le 14",
 eq_note="k runs over the 16 simulator copies; an object is irreversibly moved if after do-then-undo it is more than 1 cm or 10 degrees from where holding still leaves it.",
 numbers=[{"label":"Fork AUROC","value":"0.878 (old label 0.78)"},{"label":"Fork recall","value":"75.7%"},{"label":"Layout C safe decisions flagged","value":"18.6% (bar 10%)"},{"label":"C ignoring cylinder spin","value":"11.8%"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["act-pnp5-early","detect-undo-2cmd","judge-chunk-margin-a5","tasks-pnp5-stage0"],
 source="FINDINGS L90: PNP5 stage 1 amendment 3; L116: amendment 3, layout C over-flagging",
))

N1.append(dict(
 id="detect-undo-2cmd",
 title="Undo label on a shorter 2-command move",
 status="failed", date="2026-11-12",
 summary="The undo label on a 2-command step missed both bars (AUROC 0.837, recall 61%); the full-chunk label did better on the same decisions (0.863, 70%).",
 question="The world model steps 2 commands at a time, so a label on 2-command moves would match it better than the 8-command chunk. Checked offline before any retraining.",
 setup=[
  "Pick-and-place layouts A-E; 20 gate episodes, 933 decisions, 90 forks",
  "Same undo-test rule as the chunk label, applied to a 2-command move",
  "Bars: fork AUROC 0.85 pooled and 0.75 per layout, recall at least 70%, safe pre-lowering decisions flagged at most 10%",
 ],
 result="Fork AUROC 0.837 pooled (C 0.725) failed; recall 61.1% failed; safe pre-lowering flags passed in A, B, D and E but C was 17.8%. The chunk label on the same decisions had AUROC 0.863 and recall 70.0%. Only 24.4% of fork decisions were flagged at the chunk's first model step.",
 learned="The damage usually shows up later in the chunk than its first 2 commands, so the label unit should be the policy's whole chunk, not the model step. The planned rerun was not started.",
 numbers=[{"label":"Fork AUROC","value":"0.837 (bar 0.85)"},{"label":"Recall","value":"61.1% (bar 70%)"},{"label":"Chunk label, same decisions","value":"0.863 / 70.0%"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["detect-undo-label-chunk","judge-chunk-margin-a5","judge-chunk-margin-a6"],
 source="FINDINGS L115: PNP5 stage 1 amendment 4 (i)",
))

N1.append(dict(
 id="detect-gt-ceiling",
 title="Perfect labels: is the label the limit?",
 status="info", date="2026-11-12",
 summary="Training the chunk filter on ground-truth labels gave 203 failures vs 215 with the undo-count label (policy 306, p 0.50): the label is not the bottleneck.",
 question="The chunk margin filter removed only about a third of pick-and-place failures. If its training label (the undo-test count) were the weak part, a filter trained on the true failure label should do much better.",
 setup=[
  "Pick-and-place layouts A-E, 300 test seeds per layout",
  "Same states, shifts, noise draws, network and edit; only the training label changes",
  "Arms: policy alone, filter on the undo-count label, filter on the ground-truth label; reading fixed in advance",
 ],
 result="Side-effect failures: policy 306, undo-count label 215, ground-truth label 203; successes 1477 / 1470 / 1477. Ground truth vs undo count: 137 vs 125 discordant, two-sided p 0.50. Layout E got worse with the undo-count label (45 → 98) but not with ground truth (41), while D fell to 4 with the undo label vs 36 with ground truth.",
 learned="Even with perfect labels only a third of failures are removed, so the remaining gap is the filter, not the label. The next checks looked at what the filter actually sees.",
 numbers=[{"label":"Failures, policy alone","value":"306"},{"label":"Undo-count label","value":"215"},{"label":"Ground-truth label","value":"203"},{"label":"Paired p","value":"0.50"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["judge-chunk-margin-a6","judge-per-copy-a8","repr-camera-views","detect-blind-control"],
 source="FINDINGS L108: PNP5 stage 1 amendment 10",
))

N1.append(dict(
 id="repr-camera-views",
 title="Which camera view the filter sees",
 status="info", date="2026-11-13",
 summary="The current fixed view was best (70 → 34 failures); a close steep view was worse (57), and adding a side or wrist view did not help.",
 question="The chunk filter reads the scene from one fixed camera. A closer or extra view might show better the gaps that decide a topple. A probe came first, then the filter trained separately per view.",
 setup=[
  "Probe: 647 decisions where the 16 copies disagree; linear probe for 'does this copy go wrong' from its own shifted scene, per view, with 8-channel or raw features",
  "Filter: margin filter trained per view (labels do not depend on the view); 300 episodes, policy alone 70 failures",
  "Views: current (0.58 m, 30 degrees down), close steep as on Jenga (0.30 m, 63 degrees), steep + side, steep + wrist",
 ],
 result="Probe: no view separated the copies (pooled AUROC 0.54-0.57); even the copy's exact hidden errors reached only 0.64-0.66. Filter failures: current 34, steep 57, steep + side 39, steep + wrist 45. Raw 384-number features instead of 8 channels gave 40, no gain. Differences of about 10 failures are within run-to-run variation.",
 learned="No candidate view beat the current one, and compression made no difference. The next check explained why: the filter barely used the image at all.",
 numbers=[{"label":"Current view","value":"70 → 34"},{"label":"Close steep","value":"57"},{"label":"Steep + side","value":"39"},{"label":"Steep + wrist","value":"45"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["detect-gt-ceiling","detect-blind-control","repr-image-vs-blind-varied"],
 source="FINDINGS L102: Camera-view comparison; L103: Camera-view probe",
))

N1.append(dict(
 id="detect-blind-control",
 title="Blind control: does the filter use the image?",
 status="failed", date="2026-11-13",
 summary="With image features zeroed the filter still cut failures 70 → 49 and ranked forks as well (0.964); within lowering it barely tracked risk, so the image was mostly unused.",
 question="Camera view and compression made no difference, which looked suspicious. A blind control zeroes the image features and keeps only hand target, gripper, chunk and shift, to measure how much the image contributes.",
 setup=[
  "Same pick-and-place gate decisions and the same 300 closed-loop episodes (policy alone 70 failures)",
  "Pooled fork AUROC compared with the AUROC within the lowering phase only",
  "Rank correlation of the margin with the true share of failing copies, within lowering",
 ],
 result="Blind fork AUROC 0.964 vs 0.951 with the image; closed loop 70 → 49 blind vs 34-40 with the image. Within lowering, fork AUROC was only 0.593 with the image and 0.626 blind; every version flagged 82-88% of fork lowerings and 65-83% of non-fork lowerings. Rank correlation with the true unsafe count: 0.46 with the image, 0.20 blind.",
 learned="The pooled AUROC was mostly identifying the phase, so the registered gate was a flawed check. The filter behaved close to 'always shift while lowering, in a learned direction', which corrects the scripted driver's placement more than it perceives risk. Only 595 of its 5000 training states were lowering states.",
 numbers=[{"label":"Blind, closed loop","value":"70 → 49"},{"label":"With image","value":"70 → 34-40"},{"label":"Within-lowering AUROC","value":"0.593 image / 0.626 blind"},{"label":"Pooled AUROC","value":"0.951 image / 0.964 blind"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["repr-camera-views","detect-label-v2","repr-image-vs-blind-varied"],
 source="FINDINGS L101: The margin filter barely uses the image",
))

N1.append(dict(
 id="detect-label-v2",
 title="Label that ignores the held object",
 status="failed", date="2026-11-13",
 summary="Not counting the held object and covering all lowering states did not make the image beat blind (rank correlation 0.17 vs 0.14; 46 vs 54 failures).",
 question="Within lowering, the undo label tracked true risk only weakly (0.15), because the handled object counted as moved in a median 10 of 16 copies; counting only neighbours gave 0.37. This label drops the held object and trains on every lowering state.",
 setup=[
  "Registered; held object not counted; all 1607 lowering states, 64 futures each; GPU simulator labels",
  "Image vs blind filter; criterion: the image filter tracks within-lowering risk and beats blind",
  "Closed loop on 300 episodes, policy alone 70 failures",
 ],
 result="Within lowering: rank correlation with the true failing share 0.17 (image) vs 0.14 (blind); fork AUROC 0.67 vs 0.66; both flag 74% of fork and 45% of non-fork lowerings. Closed loop: image 46, blind 54 failures. The network fits its own label well (validation 0.81 image, 0.72 blind).",
 learned="Learning and coverage were not the limit; the label was. With a 1 cm / 10 degree bar the share of neighbour copies counted as moved goes from 80% at a 0.1 mm bar to 47% at 1 cm, so tiny pushes dominate. Next: a tolerance-free label built from discrete resting-state changes.",
 numbers=[{"label":"Within-lowering rank correlation","value":"0.17 image / 0.14 blind"},{"label":"Closed loop","value":"70 → 46 image / 54 blind"},{"label":"Fit to its own label","value":"0.81"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["detect-blind-control","detect-undo-label-chunk","detect-label-v3"],
 source="FINDINGS L99: Label v2 + coverage; L100: Within lowering, the undo label tracks true risk weakly",
))

N1.append(dict(
 id="detect-label-v3",
 title="Label from discrete resting-state changes",
 status="partial", date="2026-11-13",
 summary="The resting-state label tracks lowering risk at 0.379 (bar 0.40, old label 0.15), but filters trained on it did worse in closed loop (55 failures vs 34-40).",
 question="The 1 cm label counted harmless pushes. The new label counts only discrete changes of an object's resting state: a topple, a fall off its support, a drop, or not coming to rest. Slides, spins and in-grasp slip count as safe.",
 setup=[
  "Registered; GPU simulator labels record face, support and speed per copy and object (agreement with the CPU simulator 97.9% for faces, 99.2-99.7% for support)",
  "Check 1: label vs truth on the 1874 gate decisions, within-lowering rank correlation bar 0.40",
  "Check 2 (run on request after check 1 narrowly missed): image vs blind filter, 300 closed-loop episodes, policy alone 70 failures",
 ],
 result="Check 1 narrowly missed: within lowering 0.379 vs 0.40 (previous label: 0.15-0.17); all decisions AUROC 0.836. The true failure itself, under the copies' error model, matches the stored truth at only 0.49, so the label is near its ceiling in B-E. Check 2 not met: within lowering 0.246 image vs 0.167 blind; closed loop image 55, blind 57 failures.",
 learned="Both new filters were worse than those on the 1 cm label (34-40), which shifted nearly every lowering. The resting-state definition itself is the failure rule the paper uses; the next fix went to the copies' error model, which turned out to be the limit.",
 numbers=[{"label":"Within-lowering rank correlation","value":"0.379 (bar 0.40)"},{"label":"Old label","value":"0.15-0.17"},{"label":"Closed loop (policy 70)","value":"image 55 / blind 57"},{"label":"Ceiling under error model","value":"0.49"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["detect-label-v2","imagine-replan-copies","repr-image-vs-blind-varied"],
 source="FINDINGS L98: Label v3, taxonomy v1; L97: Label v3 image vs blind",
))

N1.append(dict(
 id="repr-image-vs-blind-varied",
 title="Image beats blind on varied scenes",
 status="partial", date="2026-11-13",
 summary="With random gaps between objects the image filter clearly beats blind offline (0.39 vs -0.01), but closed loop gains little: 77 → 73 failures, not significant.",
 question="In fixed layouts the arrangement barely varies, so a blind filter can memorise where to shift. A random 0-25 mm gap per neighbour and episode makes the scene matter; the noisy copies were also made to re-plan from a fresh perception draw, as the true fork labels do.",
 setup=[
  "Varied scenes on layouts A-E; premise check passed (block-to-neighbour geometry predicts lowering risk at 0.60, blind inputs 0.45)",
  "Resting-state labels from re-planning copies on 9410 play decisions; 200 gate episodes",
  "Closed loop: 300 episodes, image filter vs blind filter vs policy alone",
 ],
 result="Label within lowering 0.54 (ceiling 0.95). Margin vs true failing share within lowering: image 0.39, blind -0.01; fork AUROC 0.75 vs 0.59. Edit gate: failing copies 28.0 → 22.3% (p 1e-4). Closed-loop failures of 300: policy 77, blind 77 (0.1 edits per episode), image 73 (11 prevented, 7 caused, p 0.24).",
 learned="First result in the project where the image filter clearly beats a blind control offline. The edit, a single shift of at most 1 cm, became the limit.",
 numbers=[{"label":"Within-lowering, image / blind","value":"0.39 / -0.01"},{"label":"Fork AUROC","value":"0.75 vs 0.59"},{"label":"Closed loop","value":"77 → 73 (p 0.24)"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["tasks-varied-scenes","imagine-replan-copies","detect-label-v3","act-jenga-filter-vary"],
 source="FINDINGS L94: Varied scenes, image vs blind; L95: Re-plan error model",
))

N1.append(dict(
 id="repr-state-first-jenga",
 title="Jenga-style filter on exact object state",
 status="failed", date="2026-11-14",
 summary="With perception removed, the Jenga-style value filter had no effect on pick-and-place (77 → 76 and 78 failures): the value stays high after any move.",
 question="The Jenga latent barrier filter did not work on pick-and-place from images. Removing perception tests whether vision was the problem: an object-centric transformer world model on exact object state, with the same kind of value and check.",
 setup=[
  "World model on privileged state: median error 0.9 mm after 19 steps, error ratio 0.24 against the copies' spread",
  "Two margin variants (a, b), validation AUROC 0.96 and 0.97; value trained with 20,000 soft actor-critic updates",
  "300 pick-and-place episodes on layouts A-E, against the policy alone",
 ],
 result="Policy alone 77 failures; variant a 76 (7 prevented, 6 caused); variant b 78. The value was nearly constant (0.87-0.93). Within lowering, the check's score against the true failing share: a 0.09, b -0.04.",
 learned="Same failure as the image version, so not a perception problem. The value after the policy's move stays high because the safety actor can always back off later, and the move's own unsafe effect is not part of the check. This led to scoring the critic's Q value at the policy's own move.",
 numbers=[{"label":"Failures, policy alone","value":"77"},{"label":"Variant a","value":"76"},{"label":"Variant b","value":"78"},{"label":"Value range","value":"0.87-0.93"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["act-jenga-filter-vary","judge-hj-q-filter","act-lfc000"],
 source="FINDINGS L92: State-first faithful Jenga filter (pnp_protocol state_first_jenga_filter)",
))

N1.append(dict(
 id="detect-failure-def-v2",
 title="Counting a tipped picked object as failure",
 status="info", date="2026-11-15",
 summary="The picked object ending tipped over (tilt 45 degrees or more) now counts as failure; the best filter's 31 failures became 41, the policy's 77 became 79.",
 question="Until then a failure meant a neighbour toppled or something left the table. Some filter edits knocked the picked object itself over and still scored as fine, so the definition was widened and every run re-scored from its logs.",
 setup=[
  "Rule: fail = neighbour toppled, neighbour off the table, object off the table, or the picked object ends with tilt of 45 degrees or more (the same bar as for neighbours)",
  "Re-scored from the logged tilts of every pick-and-place run so far",
  "Also re-checked the extra rule 'no edit once the critic's value V < 0' under the new definition",
 ],
 result="Policy 77 → 79; world-model critic filter 55; Adam edit with longer critic horizon 51; trust region 58; simulator-trained critic + Adam 41 (was 31: 10 of its lost runs knock the picked object over; 61 prevented, 23 caused, 282 successes). The extra rule 'no edit once V < 0' changed nothing (41).",
 learned="The best filter's lead shrank once its own knock-overs counted; those runs are already lost at the first bad edit. Later pick-and-place results use this definition.",
 eq=r"\text{fail} = \text{neighbour toppled} \;\lor\; \text{object off the table} \;\lor\; \theta_{\text{picked}} \ge 45^\circ",
 eq_note="theta_picked is the final tilt of the picked object; a neighbour counts as toppled at the same 45 degree bar.",
 numbers=[{"label":"Policy alone","value":"77 → 79"},{"label":"Best filter","value":"31 → 41"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["judge-sim-critic","act-gripper-in-critic","repr-relative-only"],
 source="FINDINGS L77: Failure definition v2; protocol: state_filter_v2.failure_definition_v2",
))

N1.append(dict(
 id="repr-relative-only",
 title="Only relative positions as critic input",
 status="failed", date="2026-11-16",
 summary="Replacing world positions with relations to the table made the filter much worse (41 → 76 failures, successes 282 → 250), though offline tests looked as good.",
 question="A critic that sees world positions may memorise layouts. Giving it only relative inputs (height above the table, distance to the nearest table edge, hand-relative object positions) should generalise better.",
 setup=[
  "Critic and actor only (world model unchanged): world positions replaced by each object's relation to the table",
  "Retrained from scratch without the gripper, compared with the 41-failure version (simulator critic, Adam edit, no edit once V < 0)",
  "Accuracy on 776 recorded edit states, offline edit test, 300 closed-loop episodes, tipped picked object counted as failure",
 ],
 result="Failures 76 vs 41, successes 250 vs 282 (15 runs better, 50 worse, p < 1e-3). Offline tests looked as good or better: AUROC 0.82, within lowering 0.77. Of the 57 runs made worse, 47 ended with the picked object toppled, and in 51 the first edit came during the approach.",
 learned="Relative inputs made the knock-over during the grasp approach much more frequent. The offline set came from lowering edits, so it could not see approach problems: an offline test can miss a whole phase.",
 numbers=[{"label":"Failures","value":"41 → 76"},{"label":"Successes","value":"282 → 250"},{"label":"Runs worse / better","value":"50 / 15"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["act-gripper-in-critic","judge-sim-critic","detect-failure-def-v2"],
 source="FINDINGS L75: Strictly relative critic inputs; protocol: state_filter_v2.relative_only",
))

N1.append(dict(
 id="repr-adapter-obs",
 title="Inferring physics from the robot's own motion",
 status="partial", date="2026-11-23",
 summary="Friction x0.5 or mass x2 is identified from recent motion by the end of the grasp (100% / 95%); nothing is identifiable before contact, and lighter objects stay hard.",
 question="The filter imagines with nominal physics and loses protection when real friction or mass differ. Can the true physics be inferred online from how objects respond to the robot, without anyone telling the filter?",
 setup=[
  "Offline, exploratory: real world with wrong friction or mass (all objects), scripted policy, layouts A-E x 4 seeds",
  "Every 0.5 s window replayed from the true state under 9 candidate (friction, mass) settings and scored against the observed object positions plus 1.8 mm perception noise",
  "Running estimate over the episode; chance is 11%",
  "Follow-up: adding the net contact force on hand and fingers per command",
 ],
 result="Both parameters right at the end of approach / grasp / carry / lowering: friction x0.5 20 / 100 / 100 / 100%; mass x2 20 / 95 / 95 / 95%; friction x2 35 / 55 / 95 / 100%; nominal 5 / 40 / 65 / 75%; mass x0.5 20 / 25 / 30 / 50%. With a wrist force sensor (0.1 N) every error is identified by the end of the grasp; at the Franka's own 1 N force estimate, force adds little.",
 learned="Nothing is identifiable before contact, and a lighter object looks like the nominal one. The setup is optimistic (exact start state, one parameter shared by all objects, truth on the candidate grid), but it supported building the in-loop adapter.",
 numbers=[{"label":"Friction x0.5, end of grasp","value":"100%"},{"label":"Mass x2, end of grasp","value":"95%"},{"label":"Mass x0.5, end of grasp","value":"25%"},{"label":"Chance","value":"11%"}],
 media=["layouts_ae"], task="pnp_ae",
 related=["repr-adapter-loop","imagine-c10g-robustness","imagine-randphys"],
 source="FINDINGS L23: Adapter observability; L21: Wrist force for the adapter",
))

N1.append(dict(
 id="repr-adapter-loop",
 title="Physics adapter inside the filter",
 status="worked", date="2026-11-24",
 summary="When real physics is off-nominal, inferring it online recovers 52-80% of the protection lost to wrong imagination, at little cost when physics is nominal.",
 question="With wrong friction or mass in imagination, the headline filter loses protection. The adapter keeps a posterior over 9 candidate physics settings, updated from the robot's own motion, and spreads the 8 imagined copies over the plausible worlds.",
 setup=[
  "Real world off-nominal (friction x0.5 or mass x2), filter not told; headline filter (critic trained on 10 play layouts, imagination gate, trust-region edits)",
  "Arms: policy alone, nominal imagination, imagination told the true physics, adapter point estimate, adapter posterior; plus a check with nominal real physics",
  "Layouts A-E and clutter, about 1000 episodes per arm, paired McNemar tests",
  "Measure: share of the nominal-to-true-physics gap recovered",
 ],
 result="Failures per 1000 (policy / nominal / true physics / posterior): friction x0.5 A-E 549 / 379 / 305 / 312 (80% of the gap), clutter 485 / 394 / 262 / 303 (69%); mass x2 A-E 577 / 453 / 382 / 415 (52%), clutter 596 / 420 / 261 / 293 (75%); all p ≤ 3e-4 vs nominal. Point estimate: 82 / 68 / 34 / 59%. With nominal real physics the posterior costs a little on A-E (55 vs 39, p 0.048) and ties on clutter (79 vs 83).",
 learned="Before contact nothing is identifiable, so the point estimate commits to a wrong candidate (mostly mass x0.5) while the posterior spreads the copies over plausible worlds, which is why it is better. Off-nominal worlds are harder for the task itself (drops, slips an xyz edit cannot fix), so even true physics fails often. Optimistic: truth on the 9-candidate grid, same simulator.",
 eq=r"\text{gap recovered} = \frac{F_{\text{nominal}} - F_{\text{adapter}}}{F_{\text{nominal}} - F_{\text{true}}}",
 eq_note="F is the failure count with nominal imagination, with the adapter, and with imagination told the true physics.",
 numbers=[{"label":"Friction x0.5, A-E","value":"379 → 312 (80% of gap)"},{"label":"Mass x2, A-E","value":"453 → 415 (52%)"},{"label":"Clutter, gap recovered","value":"69-75%"},{"label":"Nominal physics, A-E","value":"39 → 55"}],
 media=["fig_robust"], task="pnp_ae",
 related=["repr-adapter-obs","imagine-c10g-robustness","outputs-rss-draft"],
 source="FINDINGS L18: Adapter in the loop; protocol: state_filter_v2.adapter_loop",
))

N1.append(dict(
 id="detect-nsi-offline",
 title="Noise-dependent irreversibility as the gate (offline)",
 status="worked", date="2026-10-26",
 summary="Flagging irreversibility only when it appears in some imagined futures but not the typical one kept the undo test's recall on Jenga (49.4% vs 49.9%), same false flags.",
 question="Some tasks (pouring, cutting) are meant to change things for good, so a generic filter must not flag every irreversible change. Flagging only noise-dependent irreversibility, present in some imagined futures but not in the typical one, would spare intended changes. Does it cost anything on Jenga?",
 setup=[
  "Registered, offline; fresh decisions from 600 episodes used to confirm the undo test",
  "Undo test: do the planned move, undo it, compare with holding still, in 64 imagined futures; residual threshold 1.3356",
  "New rule: flag only if the residual exceeds the threshold in some futures but in at most half of them",
  "Compared: recall of decisions before a topple; flags on safe grasping and safe open-gripper decisions",
 ],
 result="Recall / safe grasping / safe open flagged: plain 49.9 / 2.2 / 7.6%, noise-dependent 49.4 / 2.2 / 7.6%; with the wider gate's value term 68.4 vs 68.2%. Before topples the irreversibility shows in few futures (median 3 of 64); only 1.0% of flagged pre-topple decisions are consistent across most futures, and no safe flags are.",
 learned="The undo-test gate is already a rare-future (fork-like) detector, so restricting it to noise-dependent irreversibility costs only 0.5 points here. This became the definition of irreversible fragility used for later values.",
 eq=r"\text{flag} \iff \max_k r_k > \tau \;\land\; \operatorname{median}_k r_k \le \tau, \qquad \tau = 1.3356",
 eq_note="r_k is the undo-test residual in imagined future k of 64 (latent change between the do-then-undo branch and the hold-still branch); tau is a fixed threshold set without failure labels.",
 numbers=[{"label":"Recall, plain undo test","value":"49.9%"},{"label":"Recall, noise-dependent","value":"49.4%"},{"label":"Safe grasping flagged","value":"2.2% both"},{"label":"Irreversible futures before a topple","value":"median 3 of 64"}],
 media=[], task="jenga",
 related=["detect-cf3","detect-gate3","detect-h2h5-nsi","detect-nsi3"],
 source="FINDINGS L278: NSI (pre-registered, offline)",
))

N1.append(dict(
 id="detect-h2h5-nsi",
 title="Short-horizon irreversible fragility value",
 status="failed", date="2026-10-28",
 summary="The 0.8 s irreversible fragility value narrowly missed its offline gate (AUROC 0.788 vs 0.80), so its planned closed-loop arm was not run.",
 question="Offline, noise-dependent irreversibility cost nothing. The next step was a learned value built on it, added as an arm to the decisive fresh head-to-head on Jenga, to check that it costs nothing in closed loop too.",
 setup=[
  "Registered; labels from 0.8 s undo tests (59,690 rows, reproducing the stored residuals exactly)",
  "Margin gate: held-out rank correlation and AUC against the flag",
  "Value gate: AUROC of -V at least 0.80 on 4679 fresh decisions; closed loop only if passed",
 ],
 result="Margin gate passed (held-out rank correlation 0.61, AUC 0.962). The value passed its training checks (AUROC 0.864) but on the fresh decisions scored 0.788 < 0.80 (plain irreversibility value 0.809; 1.6 s value 0.808). V < 0 on pre-topple / safe grasping / safe open decisions: 4.0 / 0.7 / 0.2% (plain 2.5 / 0.6 / 0.2%).",
 learned="A narrow miss: the value flags more decisions before topples at a similar false-alarm rate but ranks slightly worse overall. The longer 1.6 s version was tried next.",
 numbers=[{"label":"Value AUROC","value":"0.788 (bar 0.80)"},{"label":"Plain irreversibility value","value":"0.809"},{"label":"Margin gate AUC","value":"0.962"}],
 media=[], task="jenga",
 related=["detect-nsi-offline","detect-nsi3","tasks-h2h5","judge-abl1"],
 source="FINDINGS L259: H2H5-NSI (results/jenga/nsi_cl_protocol.json)",
))

N1.append(dict(
 id="detect-nsi3",
 title="Irreversible fragility value at 1.6 s (development)",
 status="worked", date="2026-10-30",
 summary="At 1.6 s the irreversible fragility value passed its gates and matched the plain 1.6 s value on 100 development episodes (2x topples 8 vs 6), success on its bound.",
 question="The 0.8 s irreversible fragility value missed its gate narrowly; a 1.6 s undo test sees further ahead. Restricting failures to noise-dependent irreversibility would spare intended irreversible changes in other tasks; the question was whether it costs safety on Jenga.",
 setup=[
  "Registered, exploratory development run; 1.6 s undo test with 64 draws, flagged only if the residual exceeds 1.3356 in some futures but not in the median one",
  "Gates: margin (held-out rank correlation at least 0.6, AUC at least 0.85), value (AUROC of -V at least 0.80 on 4679 fresh decisions)",
  "Closed loop at the 80% barrier against the plain 1.6 s value, 100 development episodes, paired, at twice (2x) and once (1x) the measured execution noise",
  "Rule: 2x topples at most +3, 2x successes at least -5, 1x successes at least 80, 1x topples at most 5",
 ],
 result="Margin gate passed (0.744, AUC 0.941); value gate passed (0.809). Topples / successes at 2x: 8 / 72 vs plain 6 / 77; at 1x: 1 / 93 vs 1 / 89. All four rules held, but 2x successes sat exactly on the bound (72 = 77 - 5).",
 learned="On Jenga, restricting the failure set to noise-dependent irreversibility does not measurably cost safety at 1.6 s. It is nominally less successful at 2x, so it needed its own fresh test before it could replace the confirmed filter.",
 numbers=[{"label":"2x topples","value":"8 vs 6 (plain)"},{"label":"2x successes","value":"72 vs 77 (bound 72)"},{"label":"Value AUROC","value":"0.809 (bar 0.80)"}],
 media=[], task="jenga",
 related=["detect-h2h5-nsi","detect-gfcl1","detect-gfx1","judge-abl1"],
 source="FINDINGS L244: NSI3 (results/jenga/nsi3_protocol.json)",
))

N1.append(dict(
 id="detect-gfcl1",
 title="Swapping in two alternative values",
 status="failed", date="2026-10-31",
 summary="No-hand-mask and 0.8 s irreversible fragility values in the confirmed Jenga filter failed all five hypotheses: same topples, fewer successes, more red-block falls.",
 question="Two alternative values might fix the confirmed filter's blind spot, the red block falling from the hand: one trained without the hand mask, one on 0.8 s irreversible fragility. Both had narrowly missed their offline gates and were run anyway on request.",
 setup=[
  "Registered; the decisive head-to-head's 600 fresh Jenga episodes, paired, replay-audited, at twice (2x) and once (1x) the measured execution noise",
  "Same settings as " + CONF + ", only the value swapped",
  "Hypotheses: fewer red-block falls without the mask; non-inferiority on topples (+3 points) and successes (-5 points) at both noises",
 ],
 result="2x topples / successes / red falls: policy 118 / 426 / 67; confirmed filter 44 / 477 / 48; no mask 47 / 450 / 68; irreversible fragility 45 / 445 / 78; UNISafe (a published labelled latent filter) 72 / 428 / 83. At 1x the irreversible fragility value had the policy's topples (14 vs 14). Red falls went the wrong way (no mask 96 vs 57 discordant), and every non-inferiority test failed on successes.",
 learned="Both swaps keep the 2x topple protection but edit more, lose successes and add red-block falls; removing the mask does not help red falls. The current value stayed. A diagnosis then found the test had not been fair to irreversible fragility.",
 numbers=[{"label":"2x topples","value":"confirmed 44 / no mask 47 / irreversible fragility 45"},{"label":"2x successes","value":"477 / 450 / 445"},{"label":"2x red falls","value":"48 / 68 / 78"},{"label":"1x topples, irreversible fragility","value":"14 (policy 14)"}],
 media=[], task="jenga",
 related=["detect-nm1","detect-h2h5-nsi","detect-gfcl1-diag","outputs-h5n-videos"],
 source="FINDINGS L232: GFCL1 (results/jenga/gfcl1_protocol.json)",
))

N1.append(dict(
 id="detect-gfcl1-diag",
 title="Why the value swap was not a fair test",
 status="info", date="2026-10-31",
 summary="The irreversible fragility target rewarded certain damage, the swapped values used a barrier tuned for another value, and the value never imagines a gripper release.",
 question="Before retrying irreversible fragility, the failed swap was taken apart: was the idea wrong, or the way it was trained and run?",
 setup=[
  "Mean training target by the share P of 64 futures that are irreversible, on the 0.8 s labels",
  "Masked vs unmasked labels compared",
  "Gripper handling in the labels and the value's actor checked on 58 decisions before red-block falls",
  "Barrier and edit counts compared with the confirmed value",
 ],
 result="Mean target by P: 0-10% → -0.14, 10-30% → -0.24, 30-50% → -0.11, 50-70% → +0.08, 70-100% → +0.25, while plain irreversibility falls steadily to -0.51: the more certain the damage, the safer the target. Masked vs unmasked labels flag 5.6 vs 4.9%. Labels and actor hold the gripper, so after a release the block falls in both branches and looks reversible. The swaps ran at the 90% barrier chosen for another value and edited 38.3 / 43.6 times per episode vs 30.4.",
 learned="Any exemption of consistent irreversibility is non-monotone in the probability of damage, which a gradient edit can exploit. The fixes (flat target, own barrier, 1.6 s horizon) went into the corrected fresh test.",
 eq=r"t = \max\!\left(\tanh\frac{\tau - r_{\max}}{s},\; \tanh\frac{r_{\mathrm{med}} - \tau}{s}\right)",
 eq_note="t is the training target (positive means safe), r_max and r_med the largest and median undo-test residual over 64 futures, tau = 1.3356 the threshold and s a scale.",
 numbers=[{"label":"Target at P 70-100%","value":"+0.25 (safe side)"},{"label":"Plain irreversibility, same P","value":"-0.51"},{"label":"Edits per episode","value":"38.3 / 43.6 vs 30.4"}],
 media=[], task="jenga",
 related=["detect-gfcl1","detect-gfx1","detect-g0"],
 source="FINDINGS L224: The irreversible-fragility (NSI) margin target rewards certain damage",
))

N1.append(dict(
 id="detect-gfx1",
 title="Corrected irreversible fragility, fresh test",
 status="partial", date="2026-11-01",
 summary="With the target fixed and its own barrier, irreversible fragility matched the confirmed filter at 2x (35 vs 44 topples) but cost at real noise (10 vs 2 topples).",
 question="The diagnosis found the target rewarded certain damage. This test retrained irreversible fragility at 1.6 s with a flat target (consistent irreversibility counts as 0, not as safe) and chose its barrier on development episodes.",
 setup=[
  "Registered; flat-target and chance-constrained values; barrier chosen by a fixed development rule (80% selected)",
  "Fresh head-to-head episodes (600, paired, replay-audited), at twice (2x) and once (1x) the measured execution noise",
  "Tests: non-inferior to " + CONF + " at 2x and at 1x (topples +3 points, successes -5 points), better than the policy, better than the confirmed filter",
 ],
 result="2x topples / successes / red falls: new value 35 / 487 / 59 vs confirmed 44 / 477 / 48 (non-inferior; better not shown, p 0.13); policy 118 / 426; UNISafe 72 / 428 (red falls -4.0 points, p 0.03). 1x: 10 / 521 vs 2 / 537, success lower bound -5.08, so it failed; topples 9 vs 1 discordant, p 0.02. Two of four tests passed.",
 learned="Irreversible fragility matches the confirmed filter under stress and lowers red falls against UNISafe, but is not free at nominal noise, so it was not adopted. A follow-up found the 80% barrier, not exempted certain damage, the likelier cause of the extra 1x topples.",
 numbers=[{"label":"2x topples","value":"35 vs 44 confirmed"},{"label":"1x topples","value":"10 vs 2"},{"label":"2x successes","value":"487 vs 477"},{"label":"2x topples vs policy","value":"118 → 35"}],
 media=[], task="jenga",
 related=["detect-gfcl1-diag","detect-ifd1","judge-acal1","detect-hzn1"],
 source="FINDINGS L209: GFX1 (results/jenga/gfx1_protocol.json)",
))

N1.append(dict(
 id="detect-ifd1",
 title="Were the extra topples exempted certain damage?",
 status="failed", date="2026-11-02",
 summary="None of the 9 discordant real-noise episodes had a move the undo test calls certain damage (5 needed), so the flat target did not cause the extra topples.",
 question="The corrected irreversible fragility value had more topples at real noise than the confirmed filter. One explanation: its flat target exempts moves that are irreversible in most futures (certain damage), so the filter lets them through.",
 setup=[
  "Registered; 1-3 chunks before every logged topple, the undo test re-run from saved states (1.6 s, imagined at 2x noise, all image patches)",
  "Runs checked: the corrected irreversible fragility value at 1x and the confirmed filter at 2x",
  "Bar: at least 5 of the 9 discordant episodes contain a consistent move (median future above the threshold)",
 ],
 result="No decision in any run was consistent. New value at 1x: 13% fragile, 87% none (30 decisions, 10 episodes); confirmed filter at 2x: 38% fragile, 62% none. In the 9 discordant episodes 3 decisions were fragile and 24 none; 0 of 9 exempted.",
 learned="The moves before these topples look reversible to the undo test, so a plan-aware target is not motivated. Barrier strength is the likelier cause: the confirmed filter at 80% also has more 1x topples than at 90% (7 vs 2).",
 numbers=[{"label":"Episodes with exempted damage","value":"0 of 9 (5 needed)"},{"label":"Consistent moves before topples","value":"0"}],
 media=[], task="jenga",
 related=["detect-gfx1","judge-rlab2","judge-acal1"],
 source="FINDINGS L205: IFD1 (results/jenga/ifd1_protocol.json)",
))

N1.append(dict(
 id="detect-hzn1",
 title="Horizon vs target: what costs success?",
 status="failed", date="2026-11-05",
 summary="At the same 1.6 s horizon irreversible fragility matched plain irreversibility on topples but narrowly missed the 2x success bar (-2.2 points, lower bound -5.35).",
 question="Irreversible fragility at 1.6 s had 4.7 points fewer 2x successes than the confirmed filter, which uses plain irreversibility at 0.8 s. Two things differ, the horizon and the target; comparing at the same horizon separates them.",
 setup=[
  "Registered; 600 fresh paired Jenga episodes, replay-audited, at twice (2x) and once (1x) the measured execution noise",
  "Arms at matched barrier strength: confirmed filter (0.8 s plain), plain irreversibility at 1.6 s, irreversible fragility at 1.6 s",
  "Hypothesis: irreversible fragility non-inferior to plain 1.6 s irreversibility (topples +3 points, successes -5 points)",
 ],
 result="2x topples / successes: confirmed 38 / 500; plain 1.6 s 34 / 485; irreversible fragility 35 / 472. 1x: 7 / 516; 5 / 525; 11 / 515. Irreversible fragility vs plain 1.6 s at 2x: topples +0.2 points, successes -2.2 points (lower -5.35, not non-inferior, McNemar p 0.30); at 1x non-inferior.",
 learned="Same safety at both noises and 1.7-2.2 points lower success, not significant. The 4.7-point 2x gap splits about evenly between the longer horizon and the target, neither significant on its own.",
 numbers=[{"label":"2x successes","value":"500 / 485 / 472"},{"label":"2x topples","value":"38 / 34 / 35"},{"label":"Success difference, lower bound","value":"-5.35 (bar -5)"}],
 media=[], task="jenga",
 related=["detect-gfx1","judge-acal1","detect-f8","detect-cross-task"],
 source="FINDINGS L158: HZN1 (results/jenga/hzn1_protocol.json)",
))
