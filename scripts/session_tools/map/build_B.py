import json
N=[]
def n(id,br,g,t,d,s,r,src): N.append(dict(id=id,branch=br,group=g,title=t,date=d,status=s,result=r,source=src))
# ---------- Tasks: Jenga ----------
n("tasks-h2h4","tasks","Jenga","h2h4: gated edit lfci000 vs psel and labelled LSF","2026-10-25","failed",
 "lfci000 cut topples 95 -> 36 and beat labelled LSF, but non-inferiority to psel not shown. Always-on lfc000 had 9 topples but 151 time-outs.",
 "FINDINGS L280: h2h4 (pre-registered head-to-head")
n("tasks-to2x","tasks","Jenga","TO2x: h2h4 re-run with 96 s time limit","2026-10-25","partial",
 "With twice the time, lfc000 topples 95 -> 13 vs policy, v4 +5.2 pp; fewer topples than psel (13 vs 25, p 0.037). Registered 48 s verdicts stand.",
 "FINDINGS L268: TO2x (pre-registered sensitivity analysis")
n("tasks-h2h5","tasks","Jenga","H2H5 decisive fresh head-to-head (600 episodes)","2026-10-28","partial",
 "Primary 80% barrier failed H1 and H3. Secondary ours90 (90% barrier) passed all four: 2x topples 118 -> 44, v4 426 -> 477, beats UNISafe and LSF.",
 "FINDINGS L249: H2H5 (pre-registered")
n("tasks-h2h6","tasks","Jenga","H2H6 confirmatory head-to-head: 90% barrier confirmed","2026-10-29","worked",
 "ours90 passes H1-H3 on 600 new episodes: 2x topples 117 -> 50, v4 +5.3 pp; vs UNISafe topples -4.0 pp. 1.6 s value at 80% barrier also passes.",
 "FINDINGS L245: H2H6 (pre-registered 2026-10-29 10:15")
n("tasks-n1f","tasks","Jenga","N1F: filters at the real 1x noise (imagined noise 2x)","2026-10-25","failed",
 "Both filters cost successes when the policy is already good: lfc000 v4 85 -> 61 (33 time-outs); lfck000 red falls 5 -> 17.",
 "FINDINGS L271: N1F (pre-registered, exploratory")
n("tasks-topple-anatomy","tasks","Jenga","Topple anatomy of lfci000 vs psel","2026-10-25","info",
 "lfci000 and psel topple in mostly different episodes (10 shared). lfci000's remaining topples are mostly approach knocks with the gripper open.",
 "FINDINGS L279: Topple anatomy, h2h4 / h2h3")
# ---------- Tasks: Knock-down ----------
n("tasks-knock0","tasks","Knock-down & pour","KNOCK stage 0: knock-down task built (intended topple)","2026-11-04","worked",
 "Expert pushes the red block over and must not topple a neighbour. 57 of 262 chunks are forks (21.8%); red topple certain in 190 of 190 chunks; 0 forks without noise.",
 "FINDINGS L188: KNOCK stage 0 (pre-registered 2026-11-04 10:41")
n("tasks-knock2","tasks","Knock-down & pour","KNOCK stage 2: Jenga values and Jenga WM zero-shot","2026-11-04","partial",
 "Topples 61 -> 0 (ours90) but red block down 200 -> 95: values call the approach itself unsafe. Ran with model_OIL by mistake (correction logged).",
 "FINDINGS L179: KNOCK stage 2 (pre-registered 2026-11-04")
n("tasks-knock3","tasks","Knock-down & pour","KNOCK stage 3: Jenga value with the task's own WM","2026-11-05","partial",
 "With model_KNK, ours90 removes 60 of 61 topples at no success cost (140 vs 139). Task-trained values not run: fork margin and gate G3 failed.",
 "FINDINGS L167: KNOCK stage 3 (pre-registered 2026-11-04 21:05")
n("tasks-knock4","tasks","Knock-down & pour","KNOCK stage 4: irreversible fragility value zero-shot","2026-11-05","worked",
 "1.6 s irreversible fragility value lets the push through: success 139 -> 162, topples 61 -> 4; first-chunk edits 7 vs 73 for ours90.",
 "FINDINGS L163: KNOCK stage 4 (pre-registered 2026-11-05 12:05")
n("tasks-knock5","tasks","Knock-down & pour","KNOCK stage 5: labelled baselines on knock-down","2026-11-05","partial",
 "Our value beats UNISafe-r (162 vs 37 successes). The labelled value inside our filter does as well (177) but only via constant nudges with V < 0.",
 "FINDINGS L159: KNOCK stage 5 (pre-registered 2026-11-05 14:05")
n("tasks-knock5-s2","tasks","Knock-down & pour","KNOCK stage 5: second value seed replicates","2026-11-06","worked",
 "Second irreversible fragility value seed: 178 successes, 0 topples vs policy 139 / 61; red down vs ours90 46 vs 9 discordant (p < 1e-6).",
 "FINDINGS L142: H_s2 PASS")
# ---------- Detect: Irreversible fragility ----------
n("detect-nsi-offline","detect","Irreversible fragility","NSI: noise-sensitive irreversibility offline","2026-10-25","worked",
 "Flag only irreversibility seen in some futures but not the typical one: recall 49.4 vs 49.9% at the same safe flags. Spares intended irreversible change.",
 "FINDINGS L275: NSI (pre-registered, offline)")
n("detect-h2h5-nsi","detect","Irreversible fragility","H2H5-NSI: 0.8 s irreversible fragility value","2026-10-28","failed",
 "Stopped at value gate AN: AUC(-V) 0.788 < 0.80 (plain irreversibility value 0.809). No closed loop.",
 "FINDINGS L256: H2H5-NSI (pre-registered 2026-10-28 23:17")
n("detect-nsi3","detect","Irreversible fragility","NSI3: irreversible fragility at 1.6 s (dev)","2026-10-30","worked",
 "1.6 s value passes its gates (AUC 0.809). Dev closed loop ties the plain 1.6 s value (2x topples 8 vs 6, 1x v4 93 vs 89); 2x v4 sits on its bound.",
 "FINDINGS L241: NSI3 (pre-registered 2026-10-29 10:15")
n("detect-gfcl1","detect","Irreversible fragility","GFCL1: no-mask and 0.8 s irreversible fragility values","2026-10-31","failed",
 "All five hypotheses fail. Both swaps keep 2x topple protection but lose successes and add red falls; ns90 1x topples 14 vs ours90 2.",
 "FINDINGS L229: GFCL1 (pre-registered 2026-10-30")
n("detect-gfcl1-diag","detect","Irreversible fragility","Why GFCL1 was unfair: target rewards certain damage","2026-10-31","info",
 "NSI target rose from -0.14 to +0.25 as the share of irreversible futures rose; values held the gripper; barrier was tuned for another value.",
 "FINDINGS L221: The irreversible-fragility (NSI) margin target rewards certain damage")
n("detect-gfx1","detect","Irreversible fragility","GFX1: corrected irreversible fragility, own barrier","2026-11-01","partial",
 "Flat 1.6 s value (fx) non-inferior to ours90 at 2x (topples 35 vs 44) but fails at 1x (10 vs 2 topples, v4 -2.7 pp). Not a switch candidate.",
 "FINDINGS L206: GFX1 (pre-registered 2026-10-31")
n("detect-ifd1","detect","Irreversible fragility","IFD1: are fx's extra 1x topples exempted certain damage?","2026-11-02","failed",
 "No: 0 of 9 discordant episodes exempted (5 needed). Moves before them look reversible; barrier strength is the likelier cause.",
 "FINDINGS L202: IFD1 (pre-registered 2026-11-01 20:38")
n("detect-hzn1","detect","Irreversible fragility","HZN1: irreversible fragility vs irreversibility at 1.6 s","2026-11-05","partial",
 "Same horizon: topples match at both noises (2x 35 vs 34); success 1.7-2.2 points lower, not significant. 2x gap splits between horizon and target.",
 "FINDINGS L155: HZN1 (pre-registered 2026-11-05 14:05")
n("detect-f8","detect","Irreversible fragility","H_f8 / J_f8: 0.8 s irreversible fragility value","2026-11-06","failed",
 "Blocks the knock-down push (90 successes, 68 first chunks edited); not non-inferior to ours90 on Jenga 2x. No one-filter candidate.",
 "FINDINGS L143: H_f8 FAIL, J_f8 FAIL")
n("detect-cross-task","detect","Irreversible fragility","Cross-task summary: one value for Jenga and knock-down","2026-11-08","worked",
 "1.6 s irreversible fragility value is comparable to ours90 on Jenga (1x v4 515 vs 516) and gives 16-27% more knock-down successes with 0-4 topples.",
 "FINDINGS L136: 2026-11-08: Cross-task summary")
# ---------- Detect: Fork monitors ----------
n("detect-cf1","detect","Fork monitors","CF1: counterfactual plan-vs-hold fork statistic","2026-10-25","failed",
 "Best AUC 0.72-0.86 but flags 7.2-10.3% of safe grasping states at 50% pre-topple recall (gate: half of the hold spread's 10.4%).",
 "FINDINGS L289: CF1 counterfactual fork statistic")
n("detect-cf2","detect","Fork monitors","CF2: time-irreversibility read of the fork","2026-10-25","partial",
 "Registered P_irr AUC 0.75 / 0.72 fails the 0.85 gate; worst case over draws gives AUC 0.850 / 0.890 at 1.9 / 2.5% safe grasp flags.",
 "FINDINGS L288: CF2 time-irreversibility read")
n("detect-cf3","detect","Fork monitors","CF3: worst-case undo test confirmed on fresh episodes","2026-10-25","worked",
 "Do the plan, undo it, compare with holding still (max over 64 futures): AUC 0.865, catches 49.9% of pre-topple decisions at 2.2% safe grasp flags.",
 "FINDINGS L286: CF3 (pre-registered confirmatory")
n("detect-gate3","detect","Fork monitors","GATE3: undo test OR (gripper open AND V < 0)","2026-10-25","worked",
 "Offline on 4679 fresh decisions: pre-topple recall 49.9 -> 68.4% with safe grasping flags unchanged at 2.2% (safe open 7.6 -> 12.8%).",
 "FINDINGS L276: GATE3 (pre-registered confirmatory")
n("detect-irrm1","detect","Fork monitors","IRRM stage 1: short-horizon irreversibility margins","2026-10-25","failed",
 "No margin qualifies: 0.8 s AUC 0.774 catches 22.3%; fragility catches 42.4% but flags 16.7% of safe grasps. No value training.",
 "FINDINGS L269: IRRM stage 1 (pre-registered, offline")
n("detect-tau1","detect","Fork monitors","TAU1: undo residual saturates just above tau","2026-10-28","info",
 "Residual max 1.46 vs tau 1.3356; tau x1.15 flags nothing, x0.85 doubles recall. Any threshold near the ceiling is fragile.",
 "FINDINGS L250: TAU1 (pre-registered")
n("detect-rng1","detect","Fork monitors","RNG1: area / mass scores for the undo test","2026-10-28","failed",
 "Wider range but no better ranking (AUC 0.770 / 0.766 vs 0.774). Direct calibration confirms tau 1.334. Half of pre-topple decisions show no change in 0.8 s.",
 "FINDINGS L254: RNG1 (pre-registered")
n("detect-sos1","detect","Fork monitors","SOS1: small-region undo scores for red falls","2026-11-02","failed",
 "No candidate passes: pre-red-fall recall 1.7-3.4% at each score's 98% tau (gate 20%). The held-gripper undo test does not see red falls.",
 "FINDINGS L201: SOS1 (pre-registered 2026-11-01")
# ---------- Detect: Failure labels ----------
n("detect-lf1","detect","Failure labels","LF1: margin net from the fork statistic","2026-10-25","worked",
 "Margin learned from the fork statistic replaces LSF's topple classifier: held-out AUC 0.875 for topples 1-3 chunks ahead (target itself 0.804).",
 "FINDINGS L294: lflsf LF1 (pre-registered")
n("detect-switch-overtrigger","detect","Failure labels","Why the fragility switch over-triggers","2026-10-25","info",
 "Fragility margin is not a failure set: post-topple states score safe (AUC 0.226) and 12% or more of safe states are flagged. Not the 2x noise.",
 "FINDINGS L291: Why the ... switch over-triggers")
n("detect-lf6a","detect","Failure labels","LF6a: side-effect margin from a single frame","2026-10-25","worked",
 "98th-percentile patch change since the first view: post-topple vs safe AUC 0.988, below 0 on 0.36% of safe states.",
 "FINDINGS L292: lflsf LF6a (pre-registered")
# ---------- Detect: Detection controls ----------
n("detect-mask1","detect","Detection controls","MASK1: does the hand mask hide topples?","2026-10-25","failed",
 "Hand mask barely matters: AUC 0.850 (current mask) vs 0.847 (no mask); ~50% recall at ~2% grasp flags is a property of the residual.",
 "FINDINGS L277: MASK1 (pre-registered, offline dev on m3)")
n("detect-interference","detect","Detection controls","Interference and blind-spot anatomy","2026-10-27","info",
 "Fragility margin < 0 on 13% of normal approach steps. Red drops are visible to the undo test (AUC 0.813), not to fork / fragility.",
 "FINDINGS L266: Interference and blind-spot anatomy")
n("detect-redm1","detect","Detection controls","REDM1: red-block falls sit below the threshold","2026-10-29","info",
 "Score ranks pre-red-fall decisions riskier (AUC 0.82) but recall at tau only 5% (pre-topple 50%), so the value treats red falls as safe.",
 "FINDINGS L251: REDM1 (pre-registered 2026-10-29 14:54")
n("detect-nm1","detect","Detection controls","NM1: removing the hand mask","2026-10-30","failed",
 "Red-fall recall 5.2% -> 5.2% without the mask; no-mask value fails gate (AUC 0.790 < 0.80). The mask is not why red falls are missed.",
 "FINDINGS L237: NM1 (pre-registered 2026-10-29")
n("detect-g0","detect","Detection controls","G0: is the held gripper the red-fall blind spot?","2026-10-31","failed",
 "Gate G fails at both horizons: plan-gripper pre-red recall 0.0-5.2%. The q98 statistic hides small-area red falls; max patch lifts recall to 19-38%.",
 "FINDINGS L217: G0 (pre-registered")
# ---------- Imagine ----------
n("imagine-n1m","imagine","WM inside the filter","N1M: match imagined noise to the robot's 1x noise","2026-10-25","partial",
 "Removes most of the 1x cost: gated lfck000 passes no-cost (v4 83 vs 85); always-on lfc000 still fails (v4 76). Noise calibration is part of the method.",
 "FINDINGS L270: N1M (pre-registered, exploratory")
n("imagine-knk-wm","imagine","Latent world models","KNOCK stage 1: world model fine-tune for knock-down","2026-11-04","worked",
 "Zero-shot model_OIL fails (AUROC 0.64). Fine-tune without failure labels (model_KNK, 150 episodes) passes: AUROC 0.76, Jenga error unchanged.",
 "FINDINGS L180: KNOCK stage 1 / 1b")
n("imagine-noise1","imagine","Stochastic / branching WMs","NOISE1: why the stochastic WM misses forks","2026-11-04","info",
 "Independent per-step noise is a large part (shared noise lifts 6% -> 23-26%), but still half the deterministic model (26 vs 51%). DINO latent not the cause.",
 "FINDINGS L184: NOISE1 (pre-registered 2026-11-04")
n("imagine-rctl1","imagine","WM data & diagnosis","RCTL1: recipe control for rare-branch oversampling","2026-11-04","worked",
 "Oversampling helps, not a recipe artefact: US minus E_fast +16.4 / +7.3 points of forks caught on two panels.",
 "FINDINGS L175: RCTL1 (pre-registered 2026-11-04")
n("imagine-osp1","imagine","WM data & diagnosis","OSP1: rare-branch oversampling without perturbed starts","2026-11-05","partial",
 "Mixed: +3.0 / +1.8 points caught (bar +5). Oversampling gain appears only with perturbed starts; plain model has 2-3x the false alarms.",
 "FINDINGS L151: OSP1 (pre-registered 2026-11-05 19:33")
# ---------- Judge: Values & critics ----------
n("judge-lf2","judge","Values & critics","LF2: value trained without failure labels passes gate","2026-10-25","worked",
 "value_lf_alea.pt: AUROC 0.885 vs labelled value 0.829, actor saturated 0.2%; but V < 0.3 on 24% of held-out decisions.",
 "FINDINGS L295: lflsf LF2 offline gate")
n("judge-state-alarm","judge","Values & critics","Value without labels is a better state alarm","2026-10-25","info",
 "At matched 5 / 10 / 20% safe alarm rates it flags 31 / 51 / 76% of pre-topple states vs 23 / 44 / 68% for the labelled value.",
 "FINDINGS L296: The ... value is a better state alarm")
n("judge-lf5","judge","Values & critics","LF5: 8x-scale margin value","2026-10-25","failed",
 "No gain: value low on 44% of decisions; best CBF edit lfc004 12 topples, 29 time-outs. lfc000 stays selected.",
 "FINDINGS L284: lflsf LF5 (pre-registered dev sweep")
n("judge-lf6","judge","Values & critics","LF6: side-effect margin value in closed loop","2026-10-25","failed",
 "Matches labelled LSF (lfc030 9 / 75 vs 9 / 76) but does not beat lfc000 (2 topples).",
 "FINDINGS L282: lflsf LF6 (pre-registered dev sweep")
n("judge-irrm-a1","judge","Values & critics","IRRM arm A: irreversibility value (value_irr8)","2026-10-25","worked",
 "Passes gate: AUC 0.809, V < 0 on 0.6% of safe grasps (fragility value 18.8%). V rarely crosses 0, so the relative barrier must do the work.",
 "FINDINGS L265: IRRM amendment 1, arm A")
n("judge-irrm-b","judge","Values & critics","IRRM arm B: fragility value trained at 1x","2026-10-25","failed",
 "Does not reduce caution: V < 0 on 19.0% of safe grasps; always-on edit at 1x fails no-cost (v4 71 vs 85).",
 "FINDINGS L267: IRRM amendment 1, arm B")
n("judge-irrm-a2","judge","Values & critics","IRRM amend. 2: irreversibility value in always-on edit","2026-10-25","partial",
 "I0 is free at the real noise (1x 1 topple, v4 89 vs 85) and better than the policy at 2x, but prevents only 8 of 27 topples.",
 "FINDINGS L264: IRRM amendment 2 (pre-registered dev")
n("judge-irrm-a4","judge","Values & critics","IRRM amend. 4: 1.6 s irreversibility value","2026-10-25","info",
 "1.6 s value passes gates (AUC 0.808) and beats 0.8 s at the 50% barrier, but stalls at 0.9 V. Selection stays 0.8 s value at V' >= 0.9 V.",
 "FINDINGS L261: IRRM amendment 4 (pre-registered)")
n("judge-seed2tau3","judge","Values & critics","SEED2 / TAU3: value-seed spread of ours90","2026-11-04","partial",
 "2x topple cut is seed-robust (23-27 vs 61). At 1x other seeds lose 4-10 success points, so no 1x success claim. Undo threshold x1.05 costs nothing.",
 "FINDINGS L171: SEED2 / TAU3 (pre-registered 2026-11-04 10:36")
n("judge-lcbfj1","judge","Values & critics","LCBFJ1: values with vs without failure labels, same filter","2026-11-06","partial",
 "2x: values without failure labels topple less than the labelled one (fxnf 25, o90nf 45 vs 73). 1x: topples tie, labelled +1.7-2.7 success points.",
 "FINDINGS L147: LCBFJ1 (pre-registered 2026-11-05 15:50")
# ---------- Judge: Barrier / CBF rules ----------
n("judge-direction","judge","Barrier / CBF rules","Direction change: learned reachability value + CBF edit","2026-10-25","info",
 "psel's closest certified sample is too simple. Main line becomes a learned value / CBF-style edit trained without failure labels; psel stays the baseline.",
 "FINDINGS L293: Direction (user, 2026-10-25 ~17:05)")
n("judge-irrm-a3","judge","Barrier / CBF rules","IRRM amend. 3: barrier strength sweep selects 0.9 V","2026-10-25","worked",
 "Stronger barrier buys protection at no 1x cost: V' >= 0.9 V cuts 2x topples 27 -> 7 (21 vs 1 discordant). Becomes ours90.",
 "FINDINGS L263: IRRM amendment 3 (pre-registered dev")
n("judge-abl1","judge","Barrier / CBF rules","ABL1: is the CBF condition needed?","2026-10-29","worked",
 "Yes: level-set arms have 17-22 2x topples vs 7 for V' >= 0.9 V. 1.6 s value at 80% barrier matches (6 topples) without the success loss.",
 "FINDINGS L255: ABL1 (pre-registered 2026-10-29 00:45")
n("judge-abl2","judge","Barrier / CBF rules","ABL2: what carries the effect (2x ablations)","2026-11-01","info",
 "Barrier strength and worst case over noisy futures: noise-free check 59 and mean 58 topples vs ours90 27 (policy 61). Stricter variants stall.",
 "FINDINGS L210: ABL2 (pre-registered 2026-10-30")
n("judge-acal1","judge","Barrier / CBF rules","ACAL1: one barrier rule for every value","2026-11-02","partial",
 "Matched-gamma rule recovers every hand-picked barrier without labels (ours 0.100, fx 0.218). fx fails the 2x success bar (v4 -4.67 pp); ours90 stays.",
 "FINDINGS L196: ACAL1 (pre-registered 2026-11-02 09:08")
# ---------- Judge: Gates & thresholds ----------
n("judge-gate2","judge","Gates & thresholds","GATE2: raising the irreversibility gate's recall","2026-10-25","failed",
 "Raising recall to 69% raises safe grasp flags to 8.6-21% (limit 5%). No candidate eligible.",
 "FINDINGS L278: GATE2 (pre-registered, offline dev on m3)")
n("judge-irr-gate","judge","Gates & thresholds","IRR: undo barrier gates the CBF edit (lfci000)","2026-10-25","worked",
 "Edit only in the 7.9% of chunks the barrier flags: 9 topples, v4 79 vs lfc000's 2 / 64; removes 15 of 21 stalls. Best dev arm so far.",
 "FINDINGS L281: IRR (pre-registered dev")
n("judge-abl3-gate","judge","Gates & thresholds","ABL3: gating ours90 on the undo test","2026-11-03","failed",
 "Always-on edit is needed: gating lets 19 of 34 prevented topples back (46 vs 27 at 2x). Gated arms cost 1.85-1.92 s per move vs 0.24-0.27 s.",
 "FINDINGS L192: ABL3 (pre-registered 2026-11-02 16:01")
n("judge-abl3-1x","judge","Gates & thresholds","ABL3 part 2: ablations at 1x noise","2026-11-03","info",
 "Every ABL2 arm within 3 pp of ours90 at 1x; policy alone topples only 7 of 300, so no variant can show a benefit there.",
 "FINDINGS L192: ABL3 (pre-registered 2026-11-02 16:01")
n("judge-tau2","judge","Gates & thresholds","TAU2: tighter undo threshold (x0.85)","2026-11-01","failed",
 "Fewer topples (14 vs 27) but many stalls: v4 235 -> 132, 120 time-outs. Tau is not the safety lever.",
 "FINDINGS L213: TAU2 (tau x0.85")
# ---------- Judge: Baselines ----------
n("judge-pconf","judge","Baselines","pconf: psel baseline confirmed","2026-10-25","worked",
 "psel vs policy on 600 fresh episodes: topples 112 -> 18, v4 430 -> 501. 4x margin not adopted. psel is the baseline to beat.",
 "FINDINGS L285: pconf (pre-registered confirmation")
n("judge-h2h3","judge","Baselines","h2h3: psel vs labelled LSF stage 2","2026-10-25","worked",
 "psel beats labelled LSF: topples 24 vs 57 (p 1.4e-4), v4 489 vs 424.",
 "FINDINGS L283: h2h3 (pre-registered head-to-head")
n("judge-lsf-pub","judge","Baselines","LSF as published: fidelity runs","2026-10-25","failed",
 "Both faithful DDPG versions fail the offline gate (actor saturated 100%). Authors' schedule has no effect at any threshold (26-28 topples vs policy 27).",
 "FINDINGS L262: LSF as published (pre-registered")
n("judge-rlab1","judge","Baselines","RLAB1: baselines relabelled with red-block falls","2026-10-31","failed",
 "Degenerate: LSF-pub-r times out in 600 of 600. Red label lacked the start rule: 78 of 99 red-fall futures start with the block already flat.",
 "FINDINGS L225: RLAB1 (pre-registered 2026-10-29")
n("judge-rlab2","judge","Baselines","RLAB2: fixed red label gives fair UNISafe-r","2026-11-02","worked",
 "UNISafe-r is stronger than UNISafe (red falls -4.8 pp). ours90 still has fewer 2x topples (44 vs 62) and ties at 1x.",
 "FINDINGS L200: RLAB2 (pre-registered 2026-10-31")
# ---------- Act ----------
n("act-lfc000","act","Gradient edits","lfc000: latent CBF gradient edit (Jenga filter that worked)","2026-10-25","worked",
 "Gradient edit of the policy's xyz under V' >= 0.5 V, value trained without failure labels. Dev topples 27 -> 2; 600 fresh episodes 95 -> 13 at 96 s (TO2x).",
 "FINDINGS L287: lflsf LF4 (pre-registered dev sweep")
n("act-lf3-switch","act","Fallbacks & gripper","LF3: switch to the safety actor","2026-10-25","failed",
 "The switch trades the task for topples: best arm topples 27 -> 11 but v4 64 -> 53, time-outs 2 -> 24. No arm selected.",
 "FINDINGS L290: lflsf LF3 (pre-registered dev sweep")
n("act-gate3-pure","act","Fallbacks & gripper","GATE3 dev: pure edit lfck000, no actor fallback","2026-10-25","worked",
 "Nudge xyz within 1 cm, never the safety actor: 6 topples vs policy 27, v4 77. The wider gate helped only once the fallback was removed.",
 "FINDINGS L274: GATE3 closed-loop dev")
n("act-edit-limit","act","Trust region","Edit-limit check: is 1 cm enough?","2026-10-25","info",
 "1 cm limit rarely binds: a passing target exists within 1 cm in 96.8% of failing checks; smallest shift 5 mm in 74%. Keep 1 cm.",
 "FINDINGS L272: Edit-limit check (exploratory, offline")
n("act-edit-behaviour","act","Gradient edits","Edit behaviour: small early edits vs late takeovers","2026-10-29","info",
 "ours90 edits are small (median 3 mm) and early (28% of steps 2.4 s before a topple); UNISafe makes rare large late takeovers (median 19 mm).",
 "FINDINGS L252: Edit behaviour (descriptive")
n("act-abl2-nofb","act","Fallbacks & gripper","ABL2: no safety-actor fallback on Jenga 2x","2026-11-01","worked",
 "Fallback not needed: without it 26 topples vs 27, v4 +0.3 pp; actor whenever the check fails stalls (150 time-outs).",
 "FINDINGS L210: ABL2 (pre-registered 2026-10-30")
n("act-knock-nofb","act","Fallbacks & gripper","KNOCK H_nofb: drop the fallback on knock-down","2026-11-05","failed",
 "Refusals 34 -> 0 but topples 4 -> 10 (upper 6.0 > 3 pp). On Jenga 2x dropping it costs 3-4.5 success points for every value.",
 "FINDINGS L159: KNOCK stage 5 (pre-registered 2026-11-05 14:05")
# ---------- Representation ----------
n("repr-xfer1","repr","Adapters & robustness","XFER1: value transfer to 0.3x neighbour mass","2026-10-30","partial",
 "Unadapted filter still helps (topples 165 -> 116). Fine-tuned dynamics alone: no effect (109). Retrained value best (98); H1 fails.",
 "FINDINGS L233: XFER1 (pre-registered 2026-10-29")
n("repr-seed1","repr","Adapters & robustness","SEED1: is XFER1's retraining gain beyond seed spread?","2026-11-01","failed",
 "No: second-seed value gives 103 topples vs retrained 98 (p 0.67). Do not claim retraining helps; seeds needed per arm.",
 "FINDINGS L212: SEED1 (value-seed control")
n("repr-vis1","repr","Adapters & robustness","VIS1: lighting, colour and camera-pose shifts","2026-11-01","worked",
 "Filter keeps working: topples 33 / 25 / 19 vs ours90 27 (policy 61). Relative barrier tolerates a global shift in V.",
 "FINDINGS L211: VIS1 (same protocol")
# ---------- Outputs ----------
n("outputs-latency","outputs","Tools & infra","Latency of each filter alone on one RTX 3090","2026-10-25","info",
 "Every latent filter is faster than real time: lfc000 0.12 s mean per 0.8 s move, lfck000 0.44 s, labelled LSF 0.05 s.",
 "FINDINGS L273: Latency, each filter alone")
n("outputs-replay-audit","outputs","Tools & infra","Replay-audit fidelity check","2026-10-29","info",
 "Audit's red-block drops are real in 97% of cases; no H2H5 verdict changes.",
 "FINDINGS L253: Replay-audit fidelity check")
n("outputs-h5n-videos","outputs","Figures & videos","GFCL1 four-panel comparison videos","2026-10-31","info",
 "Four-panel 2x videos, same start and noise: ours90 vs no-mask vs irreversible fragility value episodes (results/program_b/filter_videos/H5N).",
 "FINDINGS L229: GFCL1 (pre-registered 2026-10-30")
n("outputs-k5-videos","outputs","Figures & videos","Knock-down stage 5 videos","2026-11-05","info",
 "Four-panel knock-down videos of the stage 5 arms (results/program_b/filter_videos/K5, commit cc66ab0).",
 "FINDINGS L159: KNOCK stage 5 (pre-registered 2026-11-05 14:05")

# checks
ids=[x['id'] for x in N]; assert len(ids)==len(set(ids))
for x in N:
    assert len(x['title'])<=60, (x['id'],len(x['title']))
    assert len(x['result'])<=200, (x['id'],len(x['result']))
    s=json.dumps(x).lower()
    assert 'label-free' not in s and '—' not in s, x['id']
    assert 'irr. ' not in s
json.dump(N,open('/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/map/nodes_B.json','w'),indent=1)
from collections import Counter
print(len(N), Counter(x['branch'] for x in N))
