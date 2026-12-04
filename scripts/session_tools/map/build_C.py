import json
N=[]
def n(id,branch,group,title,date,status,result,source):
    N.append(dict(id=id,branch=branch,group=group,title=title,date=date,status=status,result=result,source=source))

ET="Early toy & generality tasks"
# ---------------- DETECT ----------------
n("detect-toy-divergence","detect","Fork monitors","Toy tipping block: perturbation divergence vs prediction","2026-09-10","partial",
  "Divergence first lost to direct prediction; after a horizon bug fix its proximity AUC rose 0.66 -> 0.94, and probe direction mattered more than probe size.",
  "git c8881ee: CORRECTION: divergence proximity AUC 0.66 -> 0.94; the weak result was a horizon bug")
n("detect-toy-basin-entropy","detect","Fork monitors","Basin entropy as a calibration-free detector (toy)","2026-09-10","worked",
  "Probe splitting matched known basin stability / basin entropy ideas; with continuous scoring recall rose 0.600 -> 1.000 and AUC 0.769 -> 0.863 on the toy.",
  "git 23ec5d6: Continuous scoring supersedes t=0: recall 0.600 -> 1.000, AUC 0.769 -> 0.863")
n("detect-fork-monitor-born","detect","Fork monitors","Execution-noise fork monitor on Jenga (stages 0-2b)","2026-09-17","partial",
  "The fork monitor (re-run the chunk under execution noise, alarm if outcomes split) was built with a fresh holdout; the dominant-split rule missed the recall gate.",
  "git f925cc4: Add the dominant-split rule and a second holdout; it misses the recall gate")
n("detect-predicted-endings","detect","Fork monitors","Fork rules on predicted endings","2026-09-18","failed",
  "On a full-state model's predicted endings the fork rules gave 0-34% recall at 7-30% false alarms vs 88% / 1% on real endings; ranking by spread still reached AUC .93.",
  "git 25b076b: End to end on predicted endings: rules fail, spread ranks at AUC .93")
n("detect-monitor-v1","detect","Fork monitors","Monitor v1: persistent two-mode split vs v0","2026-10-01","failed",
  "Gates 1 and 2 failed; monitor v0 stayed primary.",
  "git 65ab2e7: Monitor v1 result: gates 1 and 2 fail; v0 stays primary")
n("detect-uncertainty-aware","detect","Uncertainty & ensembles","Uncertainty-aware monitor (perception noise in starts)","2026-10-01","partial",
  "Sampling uncertain start poses helps at 1 mm perception error but over-alarms at 2.65 mm.",
  "git a61d8a3: Option 2 result: uncertainty-aware monitor helps at 1 mm, over-alarms at 2.65 mm")
n("detect-graded-panels","detect","Uncertainty & ensembles","Graded fork probability on fresh panels (aware vs naive)","2026-10-02","failed",
  "Fresh-panel grading not confirmed (G1 fails); the aware monitor beats the naive one, harm recall 0.88. Bayesian v2 was more cautious, not better calibrated (graded AUC 0.85).",
  "git fc68e9b: Fresh-panel fragility: not confirmed (G1 fails); aware beats naive, harm recall 0.88")
n("detect-readout-floor","detect","Fork monitors","Model-error floor in the readout (R1)","2026-10-07","worked",
  "Floor = the model's own hold-30 validation error, no labels. Fresh panel 7: cell E 72/8 -> 69/3 caught/false (false alarms -57%, 2 forks lost); halves false alarms on other models too.",
  "git 27c4bd5: WM readout fix R1 confirmed on fresh panel 7: cell E 72/8 -> 69/3")
n("detect-h30-floor","detect","Fork monitors","H30_floor readout confirmed on held-out panels","2026-10-11","worked",
  "US model with H30_floor: 85.1/4.3 caught/false on panel 7 and 89.1/5.2 on panel 6.",
  "git 0286ce0: Phase 1e addendum 3: H30_floor confirmed on held-out panels")
n("detect-monitor-final-panels","detect","Fork monitors","Monitor final test on panels 6/7 (corrected truth)","2026-10-14","worked",
  "Three-block hybrid monitor: 80/5 caught/false (any outcome), 86/6 (harm); exact-start MuJoCo probe 92/0. Hybrid halves false alarms vs plain (79.6/4.6 vs 86.1/11.6).",
  "FINDINGS L377: Monitor panels (\"our monitor 80%/5%\")")
n("detect-any-outcome-label","detect","Failure labels","Any-outcome fork label, gripper-relative events","2026-10-13","info",
  "User decision: any-outcome fork is the primary unsafe label, harm reported beside; target events made gripper-relative (dropped / tipped / off-table).",
  "git 08950ea: Label decision (user): any-outcome fork is the primary unsafe label from now on")
n("detect-perturbation-artifact","detect","Detection controls","Perception perturbations interpenetrated objects","2026-10-13","info",
  "Perturbed starts overlapped objects (median 3-4 mm); in 21/30 sampled forks objects moved with the robot still. Data corrected to planar, non-overlapping, at-rest starts.",
  "git 74cd2e6: Artifact check: perception-error perturbations interpenetrate objects")
n("detect-success-v3-audit","detect","Failure labels","Outcome audit and success definition v3","2026-10-16","info",
  "Re-audit under v3: topple claims stand (final test 2: 84 -> 26); success shrank (final test 2 v3 230 -> 248, n.s.).",
  "FINDINGS L343: RE-AUDIT under success definition v3")
n("detect-success-v4","detect","Failure labels","Success definition v4 (extracted, no topple)","2026-10-17","info",
  "v4 = no neighbour topple and red block extracted (lifted or pulled >= 2 cm). Final test 2 success claim holds: v4 276 -> 330 (p = 4e-7).",
  "FINDINGS L347: Success definition v4")
n("detect-wm-calibration","detect","Uncertainty & ensembles","Calibration of imagined topple fraction","2026-10-15","info",
  "ECE 0.155; calibrated for 20-50%, overconfident above 50%; 'no fork' plans still topple 23% in risky scenes (deterministic), 17% (hybrid).",
  "FINDINGS L389: Calibration of imagined topple fraction")
n("detect-ensemble-pick","detect","Uncertainty & ensembles","Ensemble of 4 deterministic world models","2026-10-15","partial",
  "Averaging improves the plan pick (15.7% vs ~19% single); disagreement flags 2x larger errors (spearman 0.46).",
  "FINDINGS L382: Ensemble (4 det models)")
n("detect-lead-time","detect","Fork monitors","Residual-topple timing and fork-test lead time","2026-10-23","info",
  "Policy alone: fork test at <= 2x / 3x / 4x errors warns >= 3 chunks ahead in 54 / 72 / 89% of topples, at safe alarm rates 8.3 / 16.5 / 22.7%.",
  "FINDINGS L452: Residual-topple timing + barrier-margin check on Jenga")
n("detect-redfall-check","detect","Detection controls","Red-block falls, phase-matched check","2026-10-23","partial",
  "Phase-matched, the fork test carries signal before red falls; disturbance readouts do not (AUC 0.35-0.47 closed gripper). No filter reduces red falls.",
  "FINDINGS L454: Red-block falls: does the monitor see them?")
n("detect-settle-readout","detect","Fork monitors","Settling readout for red falls","2026-10-23","failed",
  "Red fall AUC 0.25-0.33 (red-fall chunks imagined calmer); neighbour topple settle AUC 0.75. A world-model resolution limit, not pursued.",
  "FINDINGS L459: Settling readout for red falls")
n("detect-trigger-noise","detect","Detection controls","Trigger test-retest and seed pooling","2026-10-24","info",
  "The trigger is not noise-limited: retest kappa 0.80 on policy-alone states; pooling 4 seeds gives no earlier warning at a matched alarm rate.",
  "FINDINGS L465: Trigger noise and time-out mechanism")
n("detect-ensemble-disagreement","detect","Uncertainty & ensembles","Baseline: ensemble disagreement vs fork test","2026-10-24","worked",
  "Fork test warns >= 3 chunks ahead of 76.7% of topples vs 38.3% for 5-model disagreement at a matched alarm rate (lower bound +28.3 pp). Fork test wins.",
  "FINDINGS L466: Baseline monitor: world-model ensemble disagreement vs the fork test")
n("detect-relative-spread","detect","Fork monitors","Relative spread of imagined futures (plan vs hold)","2026-10-24","worked",
  "Relative spread warns 85.0% vs 76.7% for the fork test at the same alarm rate (lower bound +1.7 pp). The continuous sensitivity carries the warning.",
  "FINDINGS L467: Monitor: relative spread of the imagined futures vs the fork test")
n("detect-monrep","detect","Fork monitors","Monitor replication: relative total variance","2026-10-24","worked",
  "600 fresh episodes: tvar_rel warns 89.6% vs 79.2% for the fork test at an 11.3% alarm rate (lower bound +4.7 pp). Becomes the better monitor.",
  "FINDINGS L476: Monitor replication")
n("detect-tvar-scale","detect","Fork monitors","Imagined-error scale for the tvar_rel alarm","2026-10-25","info",
  "4x errors is the peak: 89.1 / 91.7% warned (ocl / m3) vs 76.4 / 76.7 at 2x and 65.5 / 70.0 at 12x. OR-combining with the fork test lowers it.",
  "FINDINGS L328: Imagined-error scale for the tvar_rel alarm")
n("detect-hand-masked-fork","detect","Fork monitors","Hand-masked fork test (hmf)","2026-10-24","failed",
  "Near-grasp safe alarms 48.7 -> 52.7% (gate needed ratio <= 0.7). Near-grasp forks are real scene forks outside the hand; holding still forks too.",
  "FINDINGS L322: Hand-masked fork test (hmf, pre-registered offline gate): FAIL")

# ---------------- IMAGINE ----------------
n("imagine-toy-lyapunov","imagine","WM data & diagnosis","Toy Lyapunov-exponent phases (Lorenz, bouncing ball)","2026-09-09","info",
  "Phase 1 (Lorenz) accepted with a deviation; in Phase 2 the model missed the impact dissipation, and training length, not loss weighting, was the limit.",
  "git 7b8bb87: Phase 2 sweep: training length, not loss weighting, was the lambda_3 constraint")
n("imagine-dinowm-toy","imagine","Latent world models","DINO-WM monitor on the toy tipping block","2026-09-12","worked",
  "DINO-WM failed on its own recipe but passed with rollout fine-tuning; the dense rerun raised recall 0.611 -> 0.820, matching the small recurrent model.",
  "git 1ab1f61: Phase F dense rerun: recall 0.611 -> 0.820, DINO-WM matches the shPLRNN")
n("imagine-jenga-rollout-ft","imagine","Latent world models","Rollout fine-tune of the Jenga predictor","2026-09-17","failed",
  "10x better rollouts but no fork separation on predicted endings.",
  "git ff9e7f4: Rollout fine-tune the Jenga predictor: 10x better rollouts, no separation")
n("imagine-w0-w2","imagine","WM data & diagnosis","W0-W2: response at the tipping boundary","2026-09-18","failed",
  "Neither model concentrates its response at the boundary; W1 fails its gate; a discrete head jumps everywhere; more data fixes magnitude, not localisation.",
  "git 2942033: Scaling check: data fixes response magnitude, not boundary localisation")
n("imagine-w5-graph","imagine","State world models","W5 graph dynamics on privileged state (+ MoE)","2026-09-18","failed",
  "Oracle baseline reaches 19% recall at 4% false alarms (Gate 3); oracle mixture-of-experts does not beat a single expert; a fine-timestep gain did not survive seeded repeats.",
  "git e126e83: W5 step 2: Gate 3 for the oracle baseline is 19% recall at 4% false alarms")
n("imagine-w6-onestep","imagine","State world models","W6: plain one-step model with input noise","2026-09-20","worked",
  "The plain one-step model wins; the rollout curriculum was suppressing branching.",
  "git b9593b1: W6 results: the plain one-step model wins; the rollout curriculum was suppressing branching")
n("imagine-blind-forks","imagine","WM data & diagnosis","Blind forks across 10 seeds","2026-09-21","info",
  "11 systematic blind forks at 1x errors, none at 2x; they are upright blocks pushed past their tipping angle.",
  "git c6b4678: Phase 2: blind forks across 10 seeds -- 11 systematic at 1x, none at 2x")
n("imagine-counterfactual-objective","imagine","WM data & diagnosis","Contact-window data + counterfactual objective","2026-09-22","worked",
  "Upright miss rate 0.48 / 0.40 / 0.26 / 0.25 (D0 / D0+CW / D1+CW / D2+CW), robust-blind forks 11 / 9 / 3 / 3. Coverage alone is not enough; the counterfactual loss removes them.",
  "git 502a2ae: Step 7 result: coverage alone leaves the upright blind forks; the counterfactual objective removes them")
n("imagine-program-a","imagine","WM data & diagnosis","Program A: re-observation feasibility","2026-09-29","partial",
  "Causal re-anchoring fails T1; fixed action-space pairs pass T3.",
  "git 9601388: Program A feasibility: causal re-anchoring fails T1; fixed action-space pairs pass T3")
n("imagine-fignet","imagine","State world models","Program B: pretrained mesh dynamics (FIGNet*)","2026-10-01","failed",
  "FIGNet* seed 1 fails against the object-level GNS baseline.",
  "git b433599: Program B G0 result: FIGNet* seed 1 fails against the object-level GNS")
n("imagine-ref-arm-r","imagine","Simulator copies","True simulator from misperceived block poses","2026-10-01","info",
  "Even the exact simulator's final decisions collapse under mm-scale perception error.",
  "git af7abee: Program B reference arm R: final decisions collapse under mm-scale perception error")
n("imagine-stochastic-token-wm","imagine","Stochastic / branching WMs","Stochastic flow-matching token world model","2026-10-03","failed",
  "Panel 4: stochastic token WM kappa 0.18 vs deterministic control 0.42. Its spread is isotropic and state-blind; deterministic dynamics amplify along branch axes.",
  "git 5f1fadf: Step 3 on panel 4: stochastic token WM fails (kappa 0.18); deterministic control 0.42")
n("imagine-step3-iter2","imagine","Latent world models","Uncertain start latents + deterministic dynamics (iter 2)","2026-10-03","failed",
  "P1 fails (kappa 0.29); dynamics, not start sampling, is the bottleneck; panel 5 not graded.",
  "git 89007d9: Step 3 iteration 2: P1 fails (kappa 0.29); dynamics, not start sampling, is the bottleneck")
n("imagine-physical-fork-label","imagine","WM data & diagnosis","Re-analysis against the physical fork label","2026-10-03","info",
  "Oracle ceiling 0.99; probes 0.70-0.81; token world models 0.19 / 0.52.",
  "git 1a62160: Re-analysis against the physical fork label")
n("imagine-step-vs-ramp","imagine","WM data & diagnosis","Step-vs-ramp diagnostic of the fork threshold","2026-10-03","info",
  "Models misplace the fork threshold (side agreement 67-70% vs 62% always-stays) more than they smooth it (3x wider).",
  "git 7268608: Step-vs-ramp diagnostic: models misplace the fork threshold")
n("imagine-phase1-factorial","imagine","Stochastic / branching WMs","Branching-WM Phase 1 factorial","2026-10-05","partial",
  "Generative cells (whole-clip flow, energy score) catch 0-3% of forks; the uncertain-start deterministic route E catches 69% at 8% false, up from 52% with fork-rich data.",
  "git 9d21550: Phase 1 complete: generative cells A-D,F fail (0-3% forks); initial-condition route E catches 69% (8% false)")
n("imagine-phase1b","imagine","WM data & diagnosis","Phase 1b: more data, object-centric, hidden cause","2026-10-06","failed",
  "No arm beats cell E (data curve flattens at ~70%); hidden-cause check fails; object-centric not better.",
  "git 4ae32a1: Phase 1b complete: no arm beats cell E (data curve flattens at ~70%)")
n("imagine-phase1c-vit","imagine","Latent world models","Phase 1c: DINO-WM ViT predictor with 3 frames","2026-10-07","failed",
  "vit3 68/12 and conv3 71/12 caught/false; neither beats cell E 69/8.",
  "git 606ef80: Phase 1c complete: vit3 (DINO-WM ViT, 3 frames) 68/12, conv3 71/12, neither beats cell E 69/8")
n("imagine-cellE-misses","imagine","WM data & diagnosis","Cell E miss analysis","2026-10-07","info",
  "Misses are contact-triggered topples where the model predicts no topple branch at all; catches are lean-triggered.",
  "git a3fe4b6: Cell E miss analysis")
n("imagine-phase1d-rebalance","imagine","WM data & diagnosis","Phase 1d: training rebalanced toward topples","2026-10-08","partial",
  "Arm R 74.7/4.7 (best learned monitor so far); fresh panel 7: 79.1/7.5 vs cell E 71.6/7.5. Proprioception gave no gain. Gate not passed.",
  "git 9d87776: Arm R on fresh panel 7: 79.1/7.5 vs cell E 71.6/7.5")
n("imagine-phase1e-us","imagine","WM data & diagnosis","Phase 1e: rebalancing by rare outcome mode (US)","2026-10-08","worked",
  "Rebalancing without failure labels. Fresh panel 6: US 85.5/11.3 (R0), 85.5/4.1 (R1) passes the gate; exact MuJoCo probe 89.1 caught.",
  "git 5b759e6: Panel 6 (fresh, 152 states, 55 forks): US 85.5/11.3 (R0), 85.5/4.1 (R1), passes the gate")
n("imagine-phase1f-curation","imagine","WM data & diagnosis","Phase 1f: data curation without failure labels","2026-10-09","failed",
  "Model L 64.0/9.4 on H (score 0.546 vs US 0.672), fails the 0.03 rule.",
  "git e4142f5: Phase 1f: L (label-free curation) 64.0/9.4 on H (score 0.546 vs US 0.672, fails the 0.03 rule")
n("imagine-gauss-te","imagine","Stochastic / branching WMs","Object-free start sampler Gauss-TE","2026-10-08","worked",
  "Spatially correlated latent noise, no objects: score 0.709 vs object-centric G 0.672 (83% caught / 12% false); learned G* 0.58. Selected sampler, not yet in the filter.",
  "FINDINGS L379: Object-free latent uncertainty EXISTS")
n("imagine-phase2-generality","imagine","Latent world models","Phase 2: cross-task generality (H2)","2026-10-09","failed",
  "US2 5.1/6.1 caught/false (score -0.01); 3-block US zero-shot 6.4/2.4. Even real futures caught only 19/78 forks with the persistent split test. Transformers lowered loss, no branching gain.",
  "git c26a415: Phase 2 H2: US2 5.1/6.1 (score -0.01), 3-block US zero-shot 6.4/2.4")
n("imagine-hybrid-t1","imagine","Stochastic / branching WMs","Hybrid WM: deterministic + residual flow head","2026-10-14","worked",
  "Three-block hybrid HYB_T1 halves false alarms vs plain: any outcome 79.6/4.6 vs 86.1/11.6. Cross-task hybrid tests did not help.",
  "FINDINGS L377: Monitor panels (\"our monitor 80%/5%\") = three-block HYBRID HYB_T1")
n("imagine-closedloop-retrain","imagine","WM data & diagnosis","Retrain the WM on closed-loop policy states","2026-10-15","worked",
  "Barrier AUC 0.69 -> 0.88 (H15) on held-out closed-loop decisions; real latent futures split 97.5% / 3.7% vs 35% / 9% for the old model.",
  "FINDINGS L371: Retrain the world model on the policy's closed-loop states")
n("imagine-model-cf","imagine","WM data & diagnosis","Counterfactual fine-tune (model_CF)","2026-10-15","worked",
  "Fork detection up: H15 AUC 0.884 -> 0.896, forks caught 45 -> 64%, false 1.3 -> 0%. Barrier gradients stayed blind to nudges.",
  "FINDINGS L381: Counterfactual fine-tune model_CF")
n("imagine-hybrid-cf","imagine","Stochastic / branching WMs","Closed-loop hybrid HYB_CF as trigger and ranker","2026-10-15","partial",
  "High-precision trigger (62% of risky caught at 4.6% false vs barrier 85% / 20%); pooled ranking 0.56 vs 0.34 but within-decision pick no better than random.",
  "FINDINGS L380: Closed-loop hybrid HYB_CF")
n("imagine-wm-ladder","imagine","WM inside the filter","World-model ladder under one optimiser","2026-10-16","info",
  "Same optimiser settings: threeblock_v3 24.8% -> closed-loop model 15.1% -> model_CF 12.4% real risk. More counterfactual data helps; the model, not the solver, explained the gap.",
  "FINDINGS L402: World-model ladder, b50 optimiser settings unchanged")
n("imagine-oil-round1","imagine","WM data & diagnosis","Optimiser-in-the-loop data round 1 (model_OIL)","2026-10-16","failed",
  "Adding 200 states of the optimiser's own proposals: 11.8% vs 12.4% real risk, within noise; rule (<= 10.4%) not met, no round 2. model_OIL still used later.",
  "FINDINGS L403: Optimiser-in-the-loop round 1")
n("imagine-ensemble-certifier","imagine","WM inside the filter","Ensemble certifier (OIL + 4 members)","2026-10-17","worked",
  "Certifying with OIL plus 4 ensemble members cuts real risk of optimised chunks 11.0% -> 7.0%.",
  "git 4cb71ca: Stage 0 passed: certifying with OIL + 4 ensemble members cuts real risk of optimised chunks 11.0% -> 7.0%")
n("imagine-full-token-dinowm","imagine","Latent world models","Full-token DINO-WM fine-tuned on counterfactual states","2026-10-23","failed",
  "One-step MSE 0.197 vs copy-last 0.339, but within-state ranking worse than model_OIL (dev h 0.55 vs 0.72). Gate fail, not adopted.",
  "FINDINGS L451: Full-token DINO-WM")
n("imagine-cert-ablation","imagine","WM inside the filter","Certificate ablation: OIL-only vs OIL + 4 ensemble","2026-10-24","info",
  "OIL-only: same neighbour risk (0.40 vs 0.40%), red +0.12 pp, 42 vs 70 s per decision. The 5-model certificate does not cause the stalls; dropping it is a speed option.",
  "FINDINGS L480: Certificate ablation, offline")
n("imagine-oracle-sensitivity","imagine","Simulator copies","Exact-simulator outcome sensitivity as an alarm (6a A0)","2026-10-24","failed",
  "Oracle warned 71.7% vs the world model's tvar_rel 90.6% at 11.3% alarms. True spread is zero until contact; the latent also sees the hand closing in.",
  "FINDINGS L320: 6a stage A0 (vo, pre-registered)")

# ---------------- JUDGE ----------------
n("judge-first-cbf-test","judge","Barrier / CBF rules","First fork-boundary CBF filter, final test 1","2026-10-15","worked",
  "300 paired episodes: topples 65 -> 47 (27 prevented / 9 caused, p = 0.002), success 179 -> 187. Real risk 9.4% -> 6.0%; the barrier trigger carries the benefit.",
  "FINDINGS L340: First filter (h_safe = 1) final test 1")
n("judge-pooled-first","judge","Barrier / CBF rules","First filter pooled replications","2026-10-16","worked",
  "1,500 episodes: topples 315 -> 206 (-35%), 143 prevented / 34 caused (p = 2e-17), success 893 -> 990.",
  "FINDINGS L341: First filter pooled replications")
n("judge-hsafe-dev7","judge","Gates & thresholds","Act one step earlier: h_safe = log2 3 (dev7)","2026-10-16","worked",
  "Require no fork even at 2x errors. dev7: 113 / 87 / 45 topples (policy / first / final filter).",
  "FINDINGS L372: Act one step earlier: h_safe = log2 3")
n("judge-final-test-2","judge","Barrier / CBF rules","Final filter, final test 2 (headline)","2026-10-16","worked",
  "600 fresh episodes: topples 114 -> 30 (95 prevented / 11 caused, p = 4e-18), success 374 -> 420; acts on 7.1% of decisions, 15.7 s per intervention.",
  "FINDINGS L339: Final filter passes final test 2")
n("judge-thresholds","judge","Gates & thresholds","O_MAX and h_safe thresholds","2026-10-16","info",
  "O_MAX = 0.484, 99th percentile of the policy's own outside-hand change (no labels). h_safe 1 -> log2 3 was chosen with dev topple counts.",
  "FINDINGS L429: O_MAX = 0.484")
n("judge-readout-flaw","judge","Barrier / CBF rules","'No fork' is not 'safe': fixed readout","2026-10-15","partial",
  "Fixed readout picks 9.0% real risk among 13 plans (random 19.9%, fork readout 19.3%), but is a poor trigger across scenes (AUC 0.57 vs barrier 0.88).",
  "FINDINGS L386: \"No fork\" is not \"safe\"")
n("judge-dev5-readout-select","judge","Barrier / CBF rules","dev5: fixed-readout selection among policy samples","2026-10-16","failed",
  "37 vs 34 topples, success 182 vs 209 (large changes, mean 33 mm); keep the final-test filter.",
  "FINDINGS L423: dev5: fixed-readout selection")
n("judge-dev6-veto","judge","Barrier / CBF rules","dev6: readout veto on the filter's choice","2026-10-16","failed",
  "85 vs 78 topples; keep the final-test filter.",
  "FINDINGS L424: dev6: readout veto")
n("judge-learned-barrier","judge","Values & critics","Learned barrier from topple labels","2026-10-16","info",
  "Trained on real topple labels, so not task-agnostic and not admissible in the filter; diagnostic CV spearman 0.59 vs 0.37 for mean disturbance.",
  "FINDINGS L405: Learned barrier (eval/learned_barrier.py)")
n("judge-lsf-build","judge","Baselines","Latent safety filter baseline build (LSF / UNISafe)","2026-10-21","info",
  "First value runs collapsed (AUROC 0.45); actor collapse found (100% saturated). UNISafe value passed its gate; dev sweep picked eps 0.10 (topples 27 -> 23).",
  "git dbfd2be: LSF (UNISafe) dev sweep: eps 0.10 selected (topples 27->23, v4 66->70)")
n("judge-h2h2-lsf","judge","Baselines","Head-to-head 2: G-CEM vs LSF as published","2026-10-22","worked",
  "300 fresh episodes: topples policy 64, LSF 55, G-CEM 19; G-CEM vs LSF -12.0 pp (p = 1.3e-6), success v4 +10.0 pp.",
  "FINDINGS L351: Head-to-head 2: G-CEM vs the latent safety filter AS PUBLISHED")
n("judge-hj-trigger","judge","Gates & thresholds","HJ idea 2: reachability trigger","2026-10-22","failed",
  "Fire if no backup certifies after the first chunk: FPR 1.0%, recall 73.9%, lead 1 chunk vs current trigger 5.2% / 92.8% / 3. Gate fail.",
  "FINDINGS L447: HJ-reachability ideas on Jenga")
n("judge-hj-viability","judge","Values & critics","HJ idea 3: learned viability value","2026-10-22","failed",
  "98.6% of states viable; held-out AUROC 0.756 < 0.85. Cheap backups certify from almost every state, so viability adds nothing.",
  "FINDINGS L447: HJ-reachability ideas on Jenga")
n("judge-relpass","judge","Barrier / CBF rules","Relative-pass test (certified edits where all fork)","2026-10-22","failed",
  "H1 / H2 fail: certified edits were riskier than the policy.",
  "git 548bdde: Deep dive: relative-pass H1 FAIL (certified edits riskier than policy)")
n("judge-random-hold","judge","Baselines","Matched-rate random-hold baseline","2026-10-23","worked",
  "Fork-triggered hold 8 topples vs random hold 34 vs policy 32 (p = 2.1e-5); random holds do not help. The benefit is the trigger's timing, not caution.",
  "FINDINGS L448: Matched-rate random-hold baseline on Jenga")
n("judge-3x-margin","judge","Gates & thresholds","3x barrier margin (cbfg3m)","2026-10-23","worked",
  "Topples 21 -> 7 vs G-CEM (p = 0.0033), -88% vs the policy; v4 +1.33 pp. Cost: 8.8 vs 3.9 interventions per episode. Adopted as default.",
  "FINDINGS L453: 3x barrier margin in closed loop")
n("judge-cvar-barrier","judge","Barrier / CBF rules","CVaR barrier vs max","2026-10-23","failed",
  "CVaR barrier gate: no gain over the max; closed.",
  "git 9ef246d: CVaR barrier gate: no gain over max (closed)")
n("judge-hj2-margin","judge","Barrier / CBF rules","HJ v2 stage A: continuous margin l(z)","2026-10-23","failed",
  "Gate fail as written (degenerate smoothness reference). negG_max AUC 0.775 and neg_log_sens_4 0.787 beat the binary margin 0.726 (1-3 chunks ahead).",
  "FINDINGS L457: HJ v2 stage A: continuous label-free margin l(z)")
n("judge-hj2-value","judge","Values & critics","HJ v2 stage B: learned reachability value","2026-10-23","failed",
  "V warns >= 3 chunks ahead of 58.3 / 66.7% of topples vs 83.3% for the trend rule at a matched alarm rate. Stage C not run.",
  "FINDINGS L460: HJ v2 stage B")
n("judge-trend-cbf","judge","Barrier / CBF rules","Trend (decrease-condition) fork-distance CBF","2026-10-24","failed",
  "Topples 13 vs 20 discordant vs G-CEM (p = 0.148), v4 lower -6.67 pp. Same load and topples as the 3x margin; 3x stays default.",
  "FINDINGS L463: Trend (decrease-condition) fork-distance CBF in closed loop")
n("judge-spread-barrier","judge","Barrier / CBF rules","Spread barrier in the filter (cbfgs)","2026-10-24","failed",
  "Topples 31 vs 22 for the 3x filter (p = 0.93); v4 -8.7 pp; more interventions and time-outs. The better alarm is not a better barrier.",
  "FINDINGS L468: Spread-barrier filter, closed loop")
n("judge-gtv-gate","judge","Gates & thresholds","Gated trigger: fork AND relative variance (gtv)","2026-10-24","failed",
  "Fixes 8.45 -> 7.0 per episode but time-outs 62 vs 62 (p = 0.57); topples 29 vs 28. The gate removed fixes that cost no time.",
  "FINDINGS L470: gtv: gated trigger, closed loop")
n("judge-lsf-step","judge","Baselines","LSF re-audit stage 1: per-model-step switch","2026-10-24","partial",
  "Checking every 0.2 s: topples 27 -> 13 with v4 66 -> 63, but the safety actor knocks the red block over after extraction (39 vs 9).",
  "FINDINGS L321: LSF re-audit, stage 1")
n("judge-lsf-alarm","judge","Baselines","LSF learned value as an early alarm","2026-10-24","failed",
  "The learned value warns >= 3 chunks ahead of 44% of topples vs 77-79% for the fork test; it acted only in the last 2 chunks in 29 of 55 topples.",
  "FINDINGS L324: Running (pre-registered): fixbench ... and LSF audit 3")
n("judge-lsf-stage2","judge","Baselines","LSF stage 2: faithful latent safety filter","2026-10-25","worked",
  "Per-step switch + pessimistic value: eps 0.30 gives topples 27 -> 9, v4 66 -> 76 on dev. Earlier LSF failures were our implementation. A strong baseline.",
  "FINDINGS L327: LSF stage 2 = the latent safety filter made faithful")

# ---------------- ACT ----------------
n("act-cem-decisive","act","Sampling (CEM)","First CEM filter (exact split test), decisive test","2026-10-14","info",
  "Task-agnostic CEM filter v1 / v2 on fixed states and paired closed loop; diagnosis: low precision, short warning window, majority-topple at decisive chunks.",
  "git 4ff44a6: Closed-loop diagnosis of filter v2: low precision, short warning window, majority-topple at decisive chunks")
n("act-barrier-gradients","act","Gradient edits","Fork-barrier gradients vs real sensitivity","2026-10-15","info",
  "Fork-barrier gradients do not track real sensitivity (nudge r = 0.12-0.15); smooth mean disturbance away from the hand does (r = 0.76).",
  "FINDINGS L388: Fork-barrier gradients don't track real sensitivity")
n("act-cbf-qp","act","Gradient edits","Offline CBF-QP v1 and v2","2026-10-15","partial",
  "v1 (fork barrier): 11.0% vs policy 10.0% real risk. v2 (mean disturbance barrier): 10.0% -> 8.0%, 17 helped / 0 hurt, median 2.6 mm.",
  "git 42eff91: CBF-QP v2: barrier = mean predicted change away from the hand")
n("act-single-cbf-opt","act","Gradient edits","Single CBF optimisation without primitives (offline)","2026-10-15","partial",
  "75 risky decisions: 27.6% -> 12.4% real risk vs selection 13.8%; hybrid selection + gradient refinement 4.4% vs 5.1% on 211 decisions.",
  "FINDINGS L425: Offline only: hybrid \"selection + gradient refinement\"")
n("act-dev4","act","Gradient edits","dev4: single gradient CBF optimisation in closed loop","2026-10-15","failed",
  "25 vs 27 topples, success 87 vs 93; keep the selection filter (protocol deviation: wrong model and horizon).",
  "FINDINGS L422: dev4: single gradient CBF optimisation")
n("act-dev8","act","Gradient edits","dev8 / dev8b: clean CBF optimisation filter","2026-10-16","partial",
  "alpha 0.5: 7 topples vs selection 6 vs policy 13, success 50 vs 55 vs 47. alpha 0.3: 9 topples, success 47. Smaller changes cost safety, not bought success.",
  "FINDINGS L393: dev8 interim")
n("act-opt-variants","act","Sampling (CEM)","Offline optimiser variants (CEM v1/v2, AL, sep50)","2026-10-16","failed",
  "All landed at 19-24% vs 12.4%; CEM v1 returned the flagged plan unchanged in 45/75 (winner's curse). Most ran on a different world model, so not comparable.",
  "FINDINGS L395: Offline optimiser variants")
n("act-dev10","act","Gradient edits","dev10: optimisation-only filter on model_OIL","2026-10-16","failed",
  "5 topples / 45 success vs same-model selection 3 / 55. Bent chunks (median 15.1 mm) break the grasp; 12 episodes never picked the block up.",
  "FINDINGS L407: dev10")
n("act-plausibility-step1","act","Trust region","Plausibility diagnostic: policy denoising error","2026-10-16","worked",
  "Optimiser edits raise the policy's own denoising error by +97% (median) vs 15% for selection; max delta separates not-lifted from success, AUC 0.67.",
  "FINDINGS L409: Step 1 plausibility diagnostic")
n("act-plausibility-cost","act","Trust region","Plausibility cost in the optimiser (step 2 / 2b)","2026-10-16","failed",
  "alpha 0.5: risk 11.4%, plausibility 0.34 (not halved). alpha 0: plausibility 0.06 but risk 15.8% > 13.8%. A safety-plausibility trade-off set by alpha.",
  "FINDINGS L415: Step 2b")
n("act-conf1","act","Gradient edits","conf1: optimisation vs selection filter","2026-10-16","failed",
  "Topples policy 59, selection 19, optimisation 31; non-inferiority fails (+4.0 pp, upper +6.9). Success v4 also fails (-8.7 pp). Optimisation filter not adopted.",
  "FINDINGS L345: conf1 confirmation test")
n("act-opt-redesign-f","act","Sampling (CEM)","Redesign F: free mm offsets, CEM and gradient","2026-10-17","failed",
  "With the ensemble certifier, CEM 5.7% and gradient 7.2% neighbour risk vs selection 0.7%, policy 2.8%; risk grows with fix size.",
  "git 269d993: Stage 2: both solvers fail with the ensemble certifier")
n("act-gcem","act","Sampling (CEM)","G-CEM: 4 coarse transforms of the policy chunk","2026-10-17","worked",
  "Speed, pause, amplitude, back-off + ensemble certifier + hold fallback. Holdout risk 2.25% vs selection 2.38%, policy 5.75%; keeps 64-67% of the chunk's motion.",
  "FINDINGS L348: Formulation G (G-CEM)")
n("act-stage4","act","Sampling (CEM)","Stage 4 closed loop: G-CEM vs selection vs hold","2026-10-18","worked",
  "Topples policy 69, selection 20, hold-and-replan 16, G-CEM 19. Pooled with 4b, G-CEM matches selection (37 vs 39). The trigger carries most of the benefit.",
  "FINDINGS L349: Stage 4 closed loop")
n("act-g2-gripper","act","Fallbacks & gripper","G2: gripper re-timed with the arm (Stage 4b)","2026-10-19","failed",
  "G2 fails non-inferiority vs selection (topples 23 vs 19); no benefit over G (23 vs 18). Holding the gripper hurts hold-and-replan.",
  "FINDINGS L350: Stage 4b closed loop")
n("act-ocem-offline","act","Sampling (CEM)","O-CEM: minimise imagined disturbance (offline)","2026-10-23","worked",
  "Holdout 1.50% vs G-CEM 2.25% (H1 pass); where every option forks, 3.71% vs policy 5.07% (p = 0.001, H2 pass).",
  "FINDINGS L449: O-CEM (fix = minimise imagined disturbance o over G's box)")
n("act-ocem-closed","act","Sampling (CEM)","O-CEM closed loop vs G-CEM","2026-10-23","failed",
  "Topples 16 vs 22 (p = 0.16); v4 -1.67 pp, lower -6.0. Equivalent within noise; G-CEM stays.",
  "FINDINGS L450: O-CEM closed loop vs G-CEM")
n("act-go-cem","act","Sampling (CEM)","GO-CEM: certificate constraint + disturbance objective","2026-10-23","failed",
  "Red fall -0.08 pp vs G-CEM-3x (upper +0.07 > 0); holds in 26% of decisions, 70 s per decision. Not adopted.",
  "FINDINGS L455: GO-CEM offline gate")
n("act-ggrip","act","Fallbacks & gripper","G-grip: gripper-timing knob","2026-10-24","failed",
  "Offline holdout passed (neighbour 2.25 -> 1.85%). Closed loop: failures 26 vs 35 discordant (p = 0.153), v4 lower -5.67 pp. Knob not kept.",
  "FINDINGS L464: G-grip (gripper-timing knob) in closed loop")
n("act-timeouts","act","Fallbacks & gripper","3x filter's success cost = time-outs","2026-10-23","info",
  "Clean non-extraction: policy 12, G-CEM 24, G-CEM-3x 32 of 300. Near the grasp the filter shrinks 3 mm creeps to zero net progress (a CBF liveness stall).",
  "FINDINGS L462: 3x filter's success cost = time-outs")
n("act-gsteer","act","Trust region","G-steer: bounded 3-D offset knob","2026-10-24","failed",
  "Offline more progress at equal risk; closed loop time-outs 73 vs 77 (p = 0.38). Time-outs come from a slower approach and failed grasps.",
  "FINDINGS L477: G-steer, closed loop")
n("act-fixcf","act","Sampling (CEM)","Counterfactual cost of one fix (fixcf)","2026-10-24","info",
  "A fix delays the first grasp by 1.36 chunks while removing 0.41 chunk of motion (excess +0.95); a hold costs 2.0. The lever is fewer fixes, not smaller ones.",
  "FINDINGS L315: What one fix costs (fixcf)")
n("act-fixbench","act","Sampling (CEM)","Fix bench: policy-sample selection vs G-CEM","2026-10-24","worked",
  "Grasp delay: G-CEM 1.36 vs selection among 16 policy samples 0.65 chunks (-0.79), topples 20 vs 23. Projection and guided denoising failed topple bounds.",
  "FINDINGS L318: Fix bench")
n("act-psel","act","Sampling (CEM)","psel: 3x filter picks among policy samples","2026-10-25","worked",
  "600 fresh episodes: time-outs 85 -> 34 (p = 1e-7), topples 16 vs 16, v4 462 -> 512 (+8.3 pp). Adopted (later dropped as not real-time).",
  "FINDINGS L302: NEW ADOPTED FILTER: psel (cbfps3m)")
n("act-gripbench","act","Fallbacks & gripper","gripbench: psel with the plan's gripper","2026-10-25","failed",
  "Success 71.3% (psel) vs 68.2% (plan's gripper), lower -8.5 pp; red falls 14.0 vs 22.5%. Gripper openings are protective; psel keeps gripper freedom.",
  "FINDINGS L303: gripbench")

# ---------------- TASKS ----------------
n("tasks-toy-systems","tasks",ET,"Toy systems: Lorenz, bouncing ball, tipping block","2026-09-10","info",
  "Early phases tested Lyapunov / divergence ideas on toys; the bouncing ball was replaced by a tipping block, a system with a real failure.",
  "git 49c5635: Phase 3: tipping block -- replace the bouncing ball with a system that has a real failure")
n("tasks-jenga-basins","tasks","Jenga","Jenga go / no-go: outcome basins exist","2026-09-14","partial",
  "Basins exist (the arm was hiding them); HDBSCAN discovers them on both the toy and Jenga.",
  "git b164f1f: Jenga go/no-go: basins exist, the arm was hiding them, discovery is the gap")
n("tasks-generality-t1-t3","tasks",ET,"Phase 2 / T1-T3 generality scenes","2026-10-12","info",
  "Extra push scenes for generality: T2 push-past-tall-object (fork rate 17%), T3 push-to-zone; later paused.",
  "git 3480523: T2 pilots: tall objects lowered below the hand (40-60 mm) -> fork rate 17%")
n("tasks-jenga-dp","tasks","Jenga","Three-block pick with the diffusion policy","2026-10-15","info",
  "Closed-loop diffusion policy in the three-block sim; with 2x execution noise at normal mass about 17% of episodes topple, the stress setting used from then on.",
  "git 0ec7f0d: Overnight: ... execution-noise scale (2x gives 17% topples at normal mass)")
n("tasks-jenga-in-dist","tasks","Jenga","Stress test must be in-distribution","2026-10-15","info",
  "Light (0.3x) neighbours were out of distribution (barrier AUC 0.68 vs 0.90); use normal mass + 2x tracking error.",
  "FINDINGS L369: Stress test must be in-distribution for the world model")
n("tasks-safelibero-l0","tasks","External benchmarks","SafeLIBERO L0: pi0.5 baseline reproduction","2026-10-19","worked",
  "Average CAR / TSR 16.8 / 59.3% vs reported 17.1 / 57.8; ~2/3 of collided episodes knock the obstacle over.",
  "FINDINGS L365: L0 baseline passes the reproduction gate")
n("tasks-safelibero-l3","tasks","External benchmarks","SafeLIBERO L3 offline fork check","2026-10-19","failed",
  "Fork score AUROC 0.54 for first contact (gate 0.7). Real forks are rare (3.8% split) and the LIBERO world model sees 0 of 13 held-out forks.",
  "FINDINGS L364: L3 offline check FAILS its pre-registered gate")
n("tasks-safelibero-l4a","tasks","External benchmarks","SafeLIBERO L4a pilot: G-CEM with pi0.5","2026-10-19","failed",
  "Exploratory, 60 paired: success 50.0 vs 61.7%, damage 83.3 vs 85.0%; no safety effect.",
  "FINDINGS L363: L4a exploratory pilot")
n("tasks-physion","tasks","External benchmarks","Physion Dominoes due diligence","2026-10-20","failed",
  "11 of 32 scenes fork (check 1 pass), but our fork test AUROC 0.50 (check 2 fail): the world model does not simulate the chain reaction.",
  "FINDINGS L357: Physion Dominoes due diligence")
n("tasks-oopsie","tasks","External benchmarks","OopsieBench pick_egg due diligence","2026-10-20","failed",
  "Check 1 passes (forks 28 / 50 / 82% of egg-damage moments at 2 / 5 / 10% noise); check 2a fails: egg damage is not a visual fork (agentview AUROC 0.55).",
  "git 086698f: OopsieBench check 2a FAILS (agentview AUROC 0.55; wrist 0.71 but <2x)")
n("tasks-safemanip","tasks","External benchmarks","SafeManip (RoboCasa, pi0.5)","2026-10-21","failed",
  "Visibility confirmed on the wrist view (AUROC 0.74), but the world-model check fails on both views (0.45 / 0.50): no generalisation to new kitchens.",
  "FINDINGS L358: SafeManip (RoboCasa365, pi0.5) visibility check")
n("tasks-toolhang","tasks","External benchmarks","robomimic ToolHang fork prevalence","2026-10-21","failed",
  "1 fork in 289 points (bar 15); failures are deterministic. Sim-benchmark hunting stops.",
  "FINDINGS L359: robomimic ToolHang fork prevalence")
n("tasks-maniskill","tasks","External benchmarks","ManiSkill3 StackPyramid / LiftPegUpright","2026-10-21","failed",
  "LiftPegUpright forks on demos and PPO, but no usable chunked policy forks (diffusion policy 1 fork / 1024). StackPyramid fails.",
  "FINDINGS L360: ManiSkill3 quick fork check + LiftPegUpright policies")
n("tasks-stackthree","tasks","External benchmarks","StackThree fork check","2026-10-22","failed",
  "Forks exist at matched noise, but the low-dim diffusion policy fails its closed-loop fork check (1/145).",
  "git 0321493: StackThree: low-dim DP fails closed-loop fork check (1/145)")
n("tasks-pillar","tasks",ET,"Pillar placement task: universality test","2026-10-22","failed",
  "Frozen Jenga G-CEM: failures policy 33, hold 63, G 43 of 300. Failures are decided at release; the deciding ~2 mm offset is below a latent patch.",
  "FINDINGS L446: Pillar task (custom MuJoCo placement)")
n("tasks-scope-jenga","tasks","Jenga","Scope narrowed to Jenga only","2026-10-22","info",
  "Out-of-scope benchmark data deleted (~200 GB, then ~33 GB); result JSONs kept.",
  "FINDINGS L435: 2026-10-22 (user OK, scope now Jenga only)")

# ---------------- REPR ----------------
n("repr-v1-dino-state","repr","Latent / vision","V1: DINO state probe + proprioception","2026-09-21","partial",
  "Vision plus proprioception matches privileged state at 1x, but mm pose error (~3.6 mm relative) is what breaks fork prediction.",
  "git cfd2188: V1 vision: state estimation transfers, but millimetre pose error is what breaks fork prediction")
n("repr-encoder-precision","repr","Latent / vision","Visual encoder precision: V-JEPA 2 vs DINOv2","2026-10-01","info",
  "V-JEPA 2 / 2.1 do not beat DINOv2 (all > 4 mm); a spatial keypoint readout reaches 2.5 mm (DINOv2, close camera).",
  "git f583528: Spatial readout: best 2.5 mm (DINOv2, close camera); V-JEPA does not beat DINOv2")
n("repr-channel-pca8","repr","Latent / vision","Token compression: channel-PCA-8 latent","2026-10-02","worked",
  "Channel-PCA 8 chosen as the token latent, the only candidate passing pose and fork tests.",
  "git 36bcbb0: Step 3 stage 0: channel-PCA 8 chosen as token latent")
n("repr-fully-visual","repr","Latent / vision","Fully visual monitor with real perception","2026-10-02","worked",
  "Real perception replicated (aware kappa 0.73-0.76); fully visual Bayesian v2 passes on panel 4 (harm recall 0.88, kappa 0.83).",
  "git 719c5de: Panel 4: fully visual Bayesian v2 passes V2 (harm recall 0.88, kappa 0.83)")
n("repr-pca8-loss","repr","Latent / vision","PCA8 latent keeps 24% of chunk-induced change","2026-10-22","info",
  "Decomposition: the compressed PCA8 latent keeps only 24% of the change a chunk induces.",
  "git 548bdde: Deep dive: ... PCA8 latent keeps 24% of chunk-induced change")
n("repr-pillar-resolution","repr","Latent / vision","DINOv2 resolution limit (pillar)","2026-10-22","info",
  "Real DINOv2 latents resolve the cube offset only to ~2.6-3.0 mm, above the 2 mm gap that decides the outcome.",
  "git f2689f6: Pillar resolution probe: real DINOv2 latents resolve the cube offset only to ~2.6-3.0 mm")
n("repr-s2s","repr","Adapters & robustness","Sim-to-sim dynamics adaptation (SimDist recipe)","2026-10-24","failed",
  "Light neighbours as the shifted world; fine-tuning dynamics on 400 decisions: warnings 69.2 vs 69.9% (lower -3.8 pp); latent error only -5%.",
  "FINDINGS L475: s2s: sim-to-sim dynamics adaptation")

# ---------------- OUTPUTS ----------------
n("outputs-refocus-monitor","outputs","Tools & infra","Repo consolidated, refocused on the monitor","2026-09-04","info",
  "World-model safety filter work consolidated into one repo; active-filtering work dropped to focus on the safety monitor.",
  "git 173bfce: Refocus repo on the safety monitor; drop the active-filtering work")
n("outputs-corl-workshop","outputs","Papers & submissions","CoRL 2026 world-model workshop papers","2026-10-07","info",
  "Two 4-page submissions (Oct 7 and Oct 12) on branching fidelity: generative WMs fail, deterministic dynamics with uncertain starts reach ~69% held-out then plateau.",
  "git fe5c0f8: Paper: two self-contained workshop submission folders (physwm Oct 7, robots-need-WM Oct 12)")
n("outputs-videos","outputs","Figures & videos","Monitor and final-test videos","2026-10-16","info",
  "2-minute three-block monitor video with ground truth; side-by-side policy vs final filter replays of final test 2 plus a highlight reel.",
  "git 03f0fe7: Side-by-side videos for final test 2 (policy alone vs final filter, replayed from saved states) + highlight reel")
n("outputs-speedups","outputs","Tools & infra","Exact speed-ups for evaluation","2026-10-14","info",
  "Early-stopped ground-truth rollouts (identical, 1.7x) and a 32-future screening mode (4.7x); later G-CEM 36 -> 27 s bit-identical.",
  "git 20ec965: Speed-ups: parallel closed-loop workers, early-stopped ground-truth rollouts (identical, 1.7x), 32-future screening mode (4.7x)")
n("outputs-alliance","outputs","Tools & infra","Closed-loop tests on the Alliance clusters","2026-10-15","info",
  "Container torch 2.9 + MuJoCo 3.13; MIG slices need OSMesa rendering (latents differ by 2.4% of between-state spread, not a cause).",
  "FINDINGS L437: Alliance")
n("outputs-data-cleanup","outputs","Tools & infra","Raw arrays deleted from finished experiments","2026-10-19","info",
  "~134 GB of regenerable raw data deleted; models, results and logs kept.",
  "FINDINGS L434: 2026-10-19 (user OK)")
n("outputs-compile","outputs","Tools & infra","torch.compile world model speed gate","2026-10-23","worked",
  "Trigger and certificate decisions 100% identical; 1.10 vs 2.22 s per call locally, 3.7x on a cluster slice. Used for whole new tests only.",
  "FINDINGS L461: torch.compile world model: speed equivalence gate")


DROP={"detect-toy-divergence","detect-monitor-v1","detect-graded-panels","detect-h30-floor","detect-success-v3-audit","detect-wm-calibration",
"detect-settle-readout","detect-trigger-noise","detect-tvar-scale","detect-relative-spread","detect-lead-time","detect-perturbation-artifact",
"imagine-toy-lyapunov","imagine-jenga-rollout-ft","imagine-blind-forks","imagine-program-a","imagine-fignet","imagine-physical-fork-label",
"imagine-step-vs-ramp","imagine-cellE-misses","imagine-phase1d-rebalance","imagine-oil-round1","imagine-cert-ablation","imagine-phase1b",
"judge-pooled-first","judge-thresholds","judge-dev6-veto","judge-learned-barrier","judge-hj-viability","judge-relpass","judge-cvar-barrier",
"judge-hj2-margin","judge-lsf-alarm",
"act-barrier-gradients","act-dev8","act-dev4","act-opt-redesign-f","act-plausibility-cost","act-ocem-closed","act-go-cem",
"tasks-safelibero-l4a","tasks-toolhang","tasks-stackthree","tasks-jenga-in-dist",
"repr-pca8-loss","outputs-data-cleanup","outputs-speedups","outputs-alliance"}
N[:]=[x for x in N if x["id"] not in DROP]
def upd(id,**kw):
    for x in N:
        if x["id"]==id: x.update(kw); return
    raise KeyError(id)
upd("detect-toy-basin-entropy",result="Probe splitting matched basin stability / basin entropy; on the toy, continuous scoring raised recall 0.600 -> 1.000 and AUC 0.769 -> 0.863.")
upd("detect-uncertainty-aware",result="Sampling uncertain start poses helps at 1 mm perception error but over-alarms at 2.65 mm. Graded fork probability on fresh panels was not confirmed (G1 fails).")
upd("detect-readout-floor",title="Model-error floor in the readout (R1, H30_floor)",
    result="Floor = the model's own hold-30 validation error, no labels. Panel 7: cell E 72/8 -> 69/3 caught/false. US + H30_floor: 85.1/4.3 (panel 7), 89.1/5.2 (panel 6).")
upd("detect-any-outcome-label",title="Label and data corrections (any-outcome fork)",
    result="Any-outcome fork became the primary label, events gripper-relative. Perturbed starts had overlapped objects (median 3-4 mm); data corrected to at-rest starts.")
upd("detect-success-v4",title="Success definitions v3 and v4 (outcome audit)",
    result="Topple claims stand under re-audit. v4 = no neighbour topple and red block extracted (>= 2 cm). Final test 2 success holds: v4 276 -> 330 (p = 4e-7).")
upd("detect-redfall-check",result="Phase-matched, the fork test carries signal before red falls; disturbance and settling readouts do not (AUC 0.25-0.47). No filter reduces red falls.")
upd("detect-monrep",title="Relative spread / total variance monitor",
    result="Spread beat the fork test 85.0 vs 76.7%; replicated on 600 fresh episodes: tvar_rel warns 89.6% vs 79.2% at 11.3% alarms (lower +4.7 pp). 4x errors is the peak scale.",
    source="FINDINGS L476: Monitor replication (also L467, L328)")
upd("imagine-counterfactual-objective",result="11 blind forks at 1x (upright blocks past tipping). Upright miss 0.48 / 0.40 / 0.26 / 0.25 (D0 / D0+CW / D1+CW / D2+CW): the counterfactual loss removes them.")
upd("imagine-phase1c-vit",title="Phase 1b / 1c: more data, object-centric, DINO-WM ViT",
    result="No arm beats cell E: data curve flattens at ~70%; object-centric not better; vit3 68/12 and conv3 71/12 vs cell E 69/8 caught/false.")
upd("imagine-phase1e-us",title="Phase 1d / 1e: rebalancing toward rare outcomes (US)",
    result="Rebalancing by rare outcome mode, without failure labels. Fresh panel 6: US 85.5/11.3 (R0), 85.5/4.1 (R1), passes the gate; exact MuJoCo probe 89.1 caught.")
upd("imagine-phase1f-curation",source="git e4142f5: Phase 1f: L 64.0/9.4 on H (score 0.546 vs US 0.672, fails the 0.03 rule)")
upd("imagine-wm-ladder",title="World-model ladder under one optimiser (+ OIL data)",
    result="Real risk: threeblock_v3 24.8% -> closed-loop 15.1% -> model_CF 12.4%. Adding the optimiser's own proposals (model_OIL) gave 11.8%, within noise.")
upd("imagine-ensemble-certifier",title="Ensemble certifier (OIL + 4 members) and ablation",
    result="Certifying with 4 extra members cut real risk of optimised chunks 11.0% -> 7.0%. Later ablation: OIL-only has the same neighbour risk, 40% faster.")
upd("judge-first-cbf-test",result="Final test 1: topples 65 -> 47 (27 / 9, p = 0.002), success 179 -> 187. Pooled 1,500 episodes: 315 -> 206 (-35%, p = 2e-17).")
upd("judge-hsafe-dev7",title="h_safe = log2 3 and O_MAX thresholds",
    result="Require no fork even at 2x errors: dev7 113 / 87 / 45 topples (policy / first / final). O_MAX = 99th pct of the policy's own change; h_safe set with dev counts.")
upd("judge-dev5-readout-select",title="dev5 / dev6: readout selection and readout veto",
    result="Fixed-readout selection: 37 vs 34 topples, success 182 vs 209. Readout veto: 85 vs 78 topples. Keep the final-test filter both times.")
upd("judge-hj-trigger",title="HJ ideas 2-3: reachability trigger, viability value",group="Values & critics",
    result="Trigger recall 73.9% vs 92.8% (gate fail). Viability value AUROC 0.756 < 0.85, 98.6% of states viable: cheap backups certify almost everywhere.")
upd("judge-hj2-value",title="HJ v2: continuous margin + reachability value",
    result="Stage A margins beat the binary one on AUC (0.787 vs 0.726). Stage B value warns 58.3 / 66.7% vs 83.3% for the trend rule. Fail.")
upd("judge-lsf-step",result="Every 0.2 s: topples 27 -> 13, v4 66 -> 63, but the actor knocks the red block over (39 vs 9). As an alarm the value warns 44% vs 77-79% (fork test).")
upd("judge-3x-margin",result="Topples 21 -> 7 vs G-CEM (p = 0.0033), -88% vs policy; v4 +1.33 pp; 8.8 vs 3.9 interventions per episode. Adopted. Fork test at 3x warns 72% >= 3 ahead.")
upd("act-cbf-qp",result="Fork-barrier gradients ignore real nudges (r = 0.12-0.15). Mean-disturbance barrier (r = 0.76): QP lowers real risk 10.0% -> 8.0%, 17 helped / 0 hurt.")
upd("act-single-cbf-opt",title="Single CBF optimisation: offline, dev4, dev8",
    result="Offline 27.6% -> 12.4% risk (selection 13.8%). Closed loop dev4 25 vs 27 topples, success 87 vs 93; dev8 7 vs 6 topples, success 50 vs 55. Selection kept.")
upd("act-opt-variants",title="Free-form optimiser variants (CEM, AL, mm offsets)",
    result="Offline variants 19-24% vs 12.4% (CEM v1 winner's curse). Redesign F with ensemble certifier: CEM 5.7%, gradient 7.2% vs selection 0.7%.")
upd("act-plausibility-step1",title="Plausibility: policy denoising error of edits",status="partial",
    result="Optimiser edits raise the policy's denoising error +97% vs 15% for selection. A plausibility cost trades safety: alpha 0 gives 0.06 but risk 15.8%.")
upd("act-ocem-offline",title="O-CEM and GO-CEM: disturbance as objective",status="failed",
    result="O-CEM passed offline (holdout 1.50% vs 2.25%) but closed loop 16 vs 22 topples (p = 0.16). GO-CEM failed its red-fall gate. G-CEM stays.")
upd("tasks-jenga-dp",result="Closed-loop diffusion policy; 2x execution noise at normal mass gives ~17% topples. Light 0.3x neighbours were out of distribution (AUC 0.68 vs 0.90).")
upd("tasks-safelibero-l3",title="SafeLIBERO L3 fork check and L4a pilot",
    result="Fork AUROC 0.54 (gate 0.7): real forks rare, world model sees 0 of 13. Pilot G-CEM + pi0.5: success 50.0 vs 61.7%, no safety effect.")
upd("tasks-maniskill",title="Other sim benchmarks: ToolHang, ManiSkill3, StackThree",
    result="ToolHang 1 fork / 289 points; ManiSkill3 has forks but no chunked policy forks (1 / 1024); StackThree low-dim DP 1/145. Sim hunting stops.")
upd("outputs-compile",result="Decisions 100% identical; 2x faster locally, 3.7x on a cluster slice. Earlier exact speed-ups: early-stopped truth rollouts 1.7x, G-CEM 36 -> 27 s.")

# checks
ids=[x['id'] for x in N]; assert len(ids)==len(set(ids))
for x in N:
    assert len(x['title'])<=60, x['title']
    assert len(x['result'])<=200, (x['id'],len(x['result']))
    for k in ('title','result','source'):
        assert '—' not in x[k] and 'label-free' not in x[k].lower()
json.dump(N,open('/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/map/nodes_C.json','w'),indent=1)
from collections import Counter
print(len(N),Counter(x['branch'] for x in N))
