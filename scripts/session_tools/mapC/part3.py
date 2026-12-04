
# Part 3: early Jenga fork-barrier filters, latent safety filter baseline, last node
N = []

FORK_EQ = r"h(p) = \log_2 \min\{\sigma \in \{0.5, 1, 2, 3\} : \text{futures of } p \text{ split at error scale } \sigma\}, \qquad \text{accept } p \iff h(p) \ge \min(h_{\text{hold}},\, h_{\text{safe}}) \ \wedge\ o(p) \le O_{\max}"

N.append(dict(
 id="judge-first-cbf-test",
 title="First fork-barrier CBF filter: final test",
 status="worked", date="2026-10-15",
 summary="The first CBF filter on Jenga, with a barrier from where imagined futures fork, cut topples 65 → 47 in its final test and 315 → 206 over 1,500 pooled episodes.",
 question="The fork monitor flags a plan when its imagined futures split under small perception and execution errors. As a control barrier: a plan is safe if its futures stay together until the errors are large, and an unsafe plan is replaced by the closest safe alternative. This was the first closed-loop filter test with the diffusion policy on the Jenga-style task (pull the middle red block without toppling its neighbours).",
 setup=[
  "Barrier: log2 of the smallest error scale (0.5, 1, 2, 3) at which 64 imagined futures of the plan split, plus a check on latent change outside the hand path",
  "Accept the policy's plan if its barrier is at least min(holding still, 1); otherwise the closest feasible of 15 policy samples and 3 simple moves",
  "Purely latent: DINOv2 world model retrained on the policy's closed-loop states; no object state, labels or goal",
  "Final test: 300 fresh episodes at 2x noise; bar: fewer topples (one-sided p < 0.05) with success down at most 10 points",
 ],
 result="Final test: topples 65 → 47 (27 prevented, 9 caused, p 0.002), success 179 → 187. Pooled over the final test and four development replications (1,500 episodes): 315 → 206 (-35%; 143 prevented, 34 caused, p 2e-17), success 893 → 990. Under the corrected success definition its final-test success went 205 → 220 (p 0.024).",
 learned="The first filter reliably cut topples. Most of its remaining failures were detected only at the topple decision itself, which motivated acting one step earlier.",
 numbers=[
  {"label": "Topples, final test", "value": "65 → 47"},
  {"label": "Topples, pooled", "value": "315 → 206"},
  {"label": "p, pooled", "value": "2e-17"},
 ],
 media=[],
 eq=FORK_EQ,
 eq_note="p is the plan, h_hold the barrier of holding still, h_safe = 1 here (no split at the measured errors), o(p) the largest latent change outside the hand path and O_max = 0.484 its 99th percentile on the policy's own decisions (set without labels).",
 task="jenga",
 related=["judge-hsafe-dev7", "judge-final-test-2", "tasks-jenga-dp", "act-cem-decisive"],
 source="FINDINGS L343: First filter (h_safe = 1) final test 1; L344 (pooled); results/jenga/cbf_final_test_protocol.json",
))

N.append(dict(
 id="judge-hsafe-dev7",
 title="Act one step earlier: no fork even at 2x errors",
 status="worked", date="2026-10-16",
 summary="Requiring no fork even at twice the execution error cut development topples to 45, vs 87 for the first filter and 113 for the policy.",
 question="Most leftover topples of the first filter (53 of 78 in a development run) were detected only within 3 decisions of the topple, 41 at the topple decision itself. A wider margin, demanding that futures stay together even at twice the errors, should act earlier.",
 setup=[
  "One change: the required barrier raised from 1 to log2 3 (no split at 0.5x, 1x or 2x the errors)",
  "600 development episodes, 2x noise",
  "Compared with the first filter and the policy on the same episodes",
  "The margin was chosen with development topple counts, so this choice did use outcomes",
 ],
 result="Topples 113 (policy) / 87 (first filter) / 45 (wider margin); success 364 / 379 / 425. By the pre-registered development rule it went to a fresh final test.",
 learned="Acting earlier roughly halved the remaining topples.",
 numbers=[
  {"label": "Topples, policy alone", "value": "113"},
  {"label": "Topples, first filter", "value": "87"},
  {"label": "Topples, wider margin", "value": "45"},
 ],
 media=[],
 eq=r"h(p) \ \ge\ \min\big(h_{\text{hold}},\ \log_2 3\big)",
 eq_note="h(p) is log2 of the smallest error scale at which the plan's 64 imagined futures split and h_hold the same for holding still; log2 3 means no split at 0.5x, 1x or 2x the errors.",
 task="jenga",
 related=["judge-first-cbf-test", "judge-final-test-2", "judge-3x-margin"],
 source="FINDINGS L375: Act one step earlier: h_safe = log2 3; results/jenga/cbf_final2_protocol.json (why)",
))

N.append(dict(
 id="judge-final-test-2",
 title="Final fork-barrier filter: test on 600 fresh episodes",
 status="worked", date="2026-10-16",
 summary="The final filter cut topples 114 → 30 and raised success 374 → 420 on 600 fresh episodes, acting on 7.1% of decisions.",
 question="The wider-margin filter won on development episodes. A pre-registered test on never-used episodes was needed before it could be called the result.",
 setup=[
  "Frozen filter: required barrier log2 3, otherwise identical to the first filter",
  "600 never-used episodes (10000-10599), 2x noise, all three arms of an episode in one cluster job",
  "Bar: fewer topples (one-sided McNemar p < 0.05) and success at most 15 lower",
  "Arms: policy alone, first filter, final filter",
 ],
 result="Topples 114 → 30 (95 prevented, 11 caused, p 4e-18); success 374 → 420; vs the first filter 52 vs 9 discordant (p 9e-9). It acts on 7.1% of decisions, median change 10 mm, 15.7 s per intervention. Under the corrected success definition: 276 → 330 (p 4e-7).",
 learned="The first headline result: a filter working purely in a learned latent, with no labels, protecting an image-based diffusion policy. Later tests showed the trigger carries most of the benefit, and the work moved on to coarse edits of the policy's own chunk and then learned values.",
 numbers=[
  {"label": "Topples", "value": "114 → 30"},
  {"label": "Successes", "value": "374 → 420"},
  {"label": "p", "value": "4e-18"},
  {"label": "Decisions acted on", "value": "7.1%"},
 ],
 media=[],
 eq=FORK_EQ.replace(r"\min(h_{\text{hold}},\, h_{\text{safe}})", r"\min(h_{\text{hold}},\, \log_2 3)"),
 eq_note="p is the plan, h_hold the barrier of holding still, o(p) the largest latent change outside the hand path and O_max = 0.484 its 99th percentile on the policy's own decisions; an unaccepted plan is replaced by the closest accepted policy sample or simple move.",
 task="jenga",
 related=["judge-hsafe-dev7", "judge-first-cbf-test", "act-conf1"],
 source="FINDINGS L342: Final filter passes final test 2; results/jenga/cbf_final2_protocol.json",
))

N.append(dict(
 id="judge-readout-flaw",
 title="'No fork' is not the same as safe",
 status="partial", date="2026-10-15",
 summary="A move that topples in every imagined future shows no fork; a fixed readout picked safer plans (9.0% risk vs 19.9% random) but was a poor alarm across scenes (AUC 0.57).",
 question="The fork readout calls a plan safe when its futures agree. But if every future topples they also agree, so certain damage reads as safe. The fix: when there is no fork, also call the plan disturbed if the mean change outside the hand is large.",
 setup=[
  "Fixed readout: no fork and mean outside-hand change above 0.5 x O_max counts as disturbed",
  "Picking among the policy's 13 plans, judged on real (simulated) futures and on imagined futures",
  "Also tested as a trigger across scenes vs the fork barrier",
 ],
 result="Picking on real futures: 9.0% real risk (random 19.9%, oracle 6.7%, fork readout 19.3%); on imagined futures 13-15%. As a trigger across scenes: AUC 0.57 vs 0.88 for the barrier.",
 learned="A good selector within a scene but a poor trigger across scenes; inside the closed-loop filter it did not beat the existing rules.",
 numbers=[
  {"label": "Risk of the picked plan", "value": "9.0%"},
  {"label": "Random pick", "value": "19.9%"},
  {"label": "Alarm AUC", "value": "0.57 vs 0.88"},
 ],
 media=[],
 eq=r"\text{no fork} \ \wedge\ \bar{o}(p) > 0.5\, O_{\max} \ \Rightarrow\ p \text{ is disturbed}",
 eq_note="\\bar{o}(p) is the mean imagined latent change outside the hand path for plan p, and O_max = 0.484 the 99th percentile of the policy's own outside-hand change.",
 task="jenga",
 related=["judge-dev5-readout-select", "detect-ensemble-pick", "act-cbf-qp"],
 source="FINDINGS L389: \"No fork\" is not \"safe\"; L390",
))

N.append(dict(
 id="judge-dev5-readout-select",
 title="Disturbance readout inside the filter",
 status="failed", date="2026-10-16",
 summary="Using the fixed readout inside the filter did not help: as a picker 37 vs 34 topples with fewer successes; as a veto 85 vs 78 topples.",
 question="Could the readout that fixes the 'no fork is safe' flaw improve the closed-loop filter, either to pick among the policy's samples or to veto the filter's choice?",
 setup=[
  "Pre-registered development runs",
  "Picker: choose among the policy's samples by the fixed readout",
  "Veto: the readout vetoes the filter's choice",
  "Compared with the current filter on the same episodes",
 ],
 result="Picker: 37 vs 34 topples, success 182 vs 209, with large changes (mean 33 mm). Veto: 85 vs 78 topples. Neither beat the filter, which was kept.",
 learned="As a picker the readout chose large changes that cost successes; the fork-barrier filter stayed.",
 numbers=[
  {"label": "Topples, picker", "value": "37 vs 34"},
  {"label": "Successes, picker", "value": "182 vs 209"},
  {"label": "Topples, veto", "value": "85 vs 78"},
 ],
 media=[], task="jenga",
 related=["judge-readout-flaw", "judge-first-cbf-test"],
 source="FINDINGS L426: dev5: fixed-readout selection; L427 (dev6: readout veto)",
))

N.append(dict(
 id="judge-lsf-build",
 title="Building the published latent safety filter",
 status="info", date="2026-10-21",
 summary="Re-implementing the published latent safety filter took several fixes: the first value collapsed (AUROC 0.45); the tuned version cut tuning topples only 27 → 23.",
 question="A published learned baseline was needed on Jenga. The latent safety filter learns a topple classifier and a reachability value in the world model's latent space from labelled failures, and switches to a safety actor when the value drops.",
 setup=[
  "Protocol fixed before any code; labelled latents from simulator traces",
  "Topple classifier and a DDPG latent reachability value, trained on the cluster",
  "Discount chosen on validation after two collapsed runs",
  "Threshold sweep 0.1-0.5 on development episodes 15000-15099",
 ],
 result="Run 1: classifier fine (98.7%), value collapsed (V about -0.47 everywhere, AUROC 0.45); run 2 also collapsed. With discount 0.95 the value passed (validation AUROC 0.785 vs 0.755 for the classifier), and the sweep selected threshold 0.10: topples 27 → 23, successes 66 → 70.",
 learned="The baseline ran, but weakly; it then lost its head-to-head clearly, and later audits found the weakness was partly our implementation (checking once per chunk, deterministic imagination).",
 numbers=[
  {"label": "First value AUROC", "value": "0.45"},
  {"label": "Topples, tuning episodes", "value": "27 → 23"},
  {"label": "Successes, tuning episodes", "value": "66 → 70"},
 ],
 media=[], task="jenga",
 related=["judge-h2h2-lsf", "judge-lsf-step", "judge-lsf-pub"],
 source="git dbfd2be: LSF (UNISafe) dev sweep: eps 0.10 selected (topples 27->23, v4 66->70); git 3cce024, d9e5356",
))

N.append(dict(
 id="judge-h2h2-lsf",
 title="Our coarse-edit filter vs the published latent filter",
 status="worked", date="2026-10-22",
 summary="On 300 fresh episodes our filter let 19 neighbours topple vs 55 for the published latent safety filter and 64 for the policy, with 10 points more success.",
 question="The fork-trigger filter with a coarse-edit fix had matched sample picking. Did it beat the published latent safety filter as first implemented?",
 setup=[
  "300 fresh episodes (17000-17299), 2x noise, cluster, pre-registered",
  "Arms: policy alone, published latent filter (threshold 0.10 from development), our coarse-edit CEM filter",
  "Coarse edits change speed, pause, amplitude or back-off of the policy's own chunk, certified by an ensemble of world models, with a hold fallback",
  "Bars: non-inferiority on all outcomes, then superiority on topples",
 ],
 result="Topples / successes / strict successes: policy 64 / 209 / 175; published filter 55 / 217 / 182; ours 19 / 247 / 215. Topples -12.0 pp (10 vs 46 discordant, p 1.3e-6); success +10.0 pp (p 9e-4); strict +11.0 pp. The published filter vs the policy: topples -3.0 pp (p 0.06).",
 learned="Our filter clearly beat the baseline as first implemented. A later audit made the baseline faithful (check every model step, value trained over noisy transitions), which made it much stronger.",
 numbers=[
  {"label": "Topples, published filter", "value": "55"},
  {"label": "Topples, ours", "value": "19"},
  {"label": "Topples, policy alone", "value": "64"},
  {"label": "p (topples)", "value": "1.3e-6"},
 ],
 media=[], task="jenga",
 related=["judge-lsf-build", "act-gcem", "act-stage4", "judge-lsf-step"],
 source="FINDINGS L354: Head-to-head 2: G-CEM vs the latent safety filter AS PUBLISHED",
))

N.append(dict(
 id="judge-hj-trigger",
 title="Reachability-style trigger and viability value",
 status="failed", date="2026-10-22",
 summary="A reachability-style trigger caught 73.9% of risky decisions vs 92.8% for the current one; a learned viability value was weak (AUROC 0.756), 98.6% of states viable.",
 question="Hamilton-Jacobi reachability suggests two upgrades: fire only when no backup move is safe after the policy's next chunk (a viability test), and learn a viability value from the filter's own certificates.",
 setup=[
  "Pre-registered, offline on 1221 recorded decisions",
  "Trigger: fire if no backup after the policy's first chunk certifies",
  "Viability value learned from our certificate on state-only backups; gate AUROC >= 0.85",
  "Using the value as a barrier only if the value gate passed",
 ],
 result="Trigger: false alarms 1.0%, recall 73.9%, lead 1 chunk, vs the current trigger's 5.2% / 92.8% / 3 chunks: failed. Value: 98.6% of states viable, held-out AUROC 0.756 < 0.85: failed; the barrier step was not run.",
 learned="Cheap backups (hold, back off) certify from almost every visited state, so viability adds nothing over the current trigger.",
 numbers=[
  {"label": "Trigger recall", "value": "73.9% vs 92.8%"},
  {"label": "Viability AUROC", "value": "0.756"},
  {"label": "States viable", "value": "98.6%"},
 ],
 media=[], task="jenga",
 related=["judge-hj2-value", "judge-random-hold"],
 source="FINDINGS L450: HJ-reachability ideas on Jenga",
))

N.append(dict(
 id="judge-random-hold",
 title="Fork-timed holds vs random holds",
 status="worked", date="2026-10-23",
 summary="The same hold-and-replan fix triggered by the fork test left 8 topples vs 34 when triggered at random at the same rate (policy 32).",
 question="Is the filter's benefit foresight, or just caution? If the fix were simply 'slow down sometimes', random holds at the same rate would help as much.",
 setup=[
  "Pre-registered, 200 paired episodes (18000-18199)",
  "Same hold-and-replan fix, triggered by the fork test or at random decisions at the same rate (realised 8.7% vs 9.6%)",
  "Primary: fork-timed vs random topples (McNemar)",
 ],
 result="Topples: policy 32, random hold 34, fork-timed hold 8 (7 vs 33 discordant, p 2.1e-5). Random holds did not help vs the policy (p 0.71). Successes +10.0 pp vs random holds.",
 learned="The benefit comes from the trigger's timing (foresight), not from caution.",
 numbers=[
  {"label": "Topples, fork-timed hold", "value": "8"},
  {"label": "Topples, random hold", "value": "34"},
  {"label": "Topples, policy alone", "value": "32"},
  {"label": "p", "value": "2.1e-5"},
 ],
 media=[], task="jenga",
 related=["act-stage4", "judge-hj-trigger", "judge-3x-margin"],
 source="FINDINGS L451: Matched-rate random-hold baseline on Jenga",
))

N.append(dict(
 id="judge-3x-margin",
 title="Wider margin: no fork up to 3x the errors",
 status="worked", date="2026-10-23",
 summary="Requiring no fork up to 3x the execution errors cut topples 21 → 7 vs the 2x margin (88% fewer than the policy), at twice the interventions.",
 question="Leftover topples were still warned too late. Extending the margin from 2x to 3x the errors should warn earlier, at the cost of more interventions.",
 setup=[
  "Pre-registered, 300 fresh episodes (19500-19799), 2x noise, cluster",
  "Coarse-edit CEM filter with error scales 0.5 / 1 / 2 / 3 and the required barrier log2 4, in trigger and certificate",
  "Bars: fewer topples (McNemar) and success lower bound above -5 pp",
  "Secondary: the same margin with an optimisation-based fix",
 ],
 result="Topples / successes: policy 60 / 213; 2x margin 21 / 235; 3x margin 7 / 239 (5 vs 19 discordant, p 0.0033; success lower bound -3.33 pp); optimisation fix 15 / 231. That is -67% topples vs the 2x margin and -88% vs the policy. Cost: 8.8 vs 3.9 interventions per episode, 72 vs 54 s each.",
 learned="The wider margin was adopted as the default; its extra interventions later showed up as time-outs.",
 numbers=[
  {"label": "Topples vs 2x margin", "value": "21 → 7"},
  {"label": "p", "value": "0.0033"},
  {"label": "Interventions per episode", "value": "8.8 vs 3.9"},
 ],
 media=[],
 eq=r"h(p) \ \ge\ \min\big(h_{\text{hold}},\ \log_2 4\big), \qquad \sigma \in \{0.5,\ 1,\ 2,\ 3\}",
 eq_note="h(p) is log2 of the smallest error scale σ at which the plan's imagined futures split (log2 4 when they never do), so the rule demands no split up to 3x the errors unless holding still is already worse.",
 task="jenga",
 related=["judge-hsafe-dev7", "judge-trend-cbf", "act-timeouts", "judge-gtv-gate"],
 source="FINDINGS L456: 3x barrier margin in closed loop; results/jenga/margin3_protocol.json",
))

N.append(dict(
 id="judge-hj2-value",
 title="Learned reachability value as an early warning",
 status="failed", date="2026-10-23",
 summary="A reachability value learned on margins without labels warned only 58.3-66.7% of topples 3+ chunks ahead, vs 83.3% for the simple trend rule.",
 question="A learned reachability value propagates danger backward in time, so it might warn earlier than the fork-distance trend rule.",
 setup=[
  "Pre-registered; trained on 1200 recorded episodes, scored on a held-out set",
  "Two margins needing no labels (negative disturbance, negative log sensitivity); value trained with a neural-CBF / reachability recipe",
  "Compared at the trend rule's held-out safe alarm rate (12.97%)",
 ],
 result="Topples warned at least 3 chunks ahead: trend rule 83.3%, values 58.3% and 66.7%: failed. The value does improve ranking over its margin (AUC 4-6 chunks ahead 0.767 / 0.778 vs 0.657 / 0.653).",
 learned="The value ranks risk better but warns later than a simple rule; the next stage was not run, and the fork-distance barrier with a decrease condition stayed the reachability-inspired element.",
 numbers=[
  {"label": "Topples warned, value", "value": "58.3% / 66.7%"},
  {"label": "Topples warned, trend rule", "value": "83.3%"},
 ],
 media=[], task="jenga",
 related=["judge-hj-trigger", "judge-trend-cbf"],
 source="FINDINGS L463: HJ v2 stage B",
))

N.append(dict(
 id="judge-trend-cbf",
 title="Decrease condition instead of a wider margin",
 status="failed", date="2026-10-24",
 summary="A 'must not get worse' rule on fork distance gave 13 vs 20 topples against the base filter (p 0.148) with the wider margin's load: no saving.",
 question="A CBF-style decrease condition (act when the fork distance is shrinking, not only when it is small) might give the wider margin's early warning with fewer interventions.",
 setup=[
  "Pre-registered, 300 fresh episodes (19800-20099), 2x noise",
  "Act at the usual level, or when the plan's barrier fell since the previous decision while still at most log2 4 and below holding still",
  "Compared with the base filter and the 3x margin",
 ],
 result="Topples / successes: policy 57 / 219; base 23 / 236; 3x margin 15 / 234; trend rule 16 / 230. Trend vs base: 13 vs 20 discordant (p 0.148), success lower bound -6.67 pp: failed. It had the 3x margin's intervention load (8.26 vs 8.59 per episode) and its topples.",
 learned="The decrease condition saves nothing over the wider margin, which stayed the default.",
 numbers=[
  {"label": "Topples, differing pairs", "value": "13 vs 20"},
  {"label": "p", "value": "0.148"},
  {"label": "Interventions per episode", "value": "8.26 vs 8.59"},
 ],
 media=[],
 eq=r"\text{act if } h_t < \min(h_{\text{hold}}, \log_2 3) \ \ \lor\ \ \big(h_t < h_{t-1} \ \wedge\ h_t \le \log_2 4 \ \wedge\ h_t < h_{\text{hold}}\big)",
 eq_note="h_t is the fork-distance barrier of the policy's plan at decision t (log2 of the smallest error scale at which its imagined futures split) and h_hold that of holding still.",
 task="jenga",
 related=["judge-3x-margin", "judge-hj2-value"],
 source="FINDINGS L466: Trend (decrease-condition) fork-distance CBF in closed loop; results/jenga/trend_protocol.json",
))

N.append(dict(
 id="judge-spread-barrier",
 title="Spread score as the filter's barrier",
 status="failed", date="2026-10-24",
 summary="Using the continuous spread of imagined futures as the barrier gave 31 vs 22 topples for the fork-barrier filter, and success fell 8.7 points.",
 question="The relative spread of imagined futures had passed a held-out monitor gate as a better alarm than the fork test. Would it also make a better barrier inside the filter?",
 setup=[
  "Pre-registered, 600 fresh episodes (20400-20999), 2x noise",
  "Barrier from the variance of 64 imagined futures (plan then hold, at 3x the errors) along their main axis",
  "Threshold set without labels to match the fork trigger's rate",
  "Same coarse-edit fix, certificate and hold fallback as the adopted filter",
 ],
 result="Topples: policy 106, adopted filter 22, spread filter 31 (28 vs 19 discordant, p 0.93); successes 435 / 470 / 418 (-8.7 pp); time-outs 23 / 73 / 112.",
 learned="A better alarm is not a better barrier.",
 numbers=[
  {"label": "Topples", "value": "31 vs 22"},
  {"label": "Success change", "value": "-8.7 pp"},
  {"label": "Time-outs", "value": "112 vs 73"},
 ],
 media=[],
 eq=r"h(p) = -\log v_1(p), \qquad \text{certify } p \iff h(p) \ge h_{\text{hold}} - 1.0",
 eq_note="v_1(p) is the variance along the principal axis of the 64 imagined end latents (plan followed by holding still, at 3x the errors), h_hold the same score for holding still, and 1.0 was set without labels to match the fork trigger's rate.",
 task="jenga",
 related=["detect-monrep", "judge-3x-margin", "judge-gtv-gate"],
 source="FINDINGS L471: Spread-barrier filter, closed loop; results/jenga/scl_protocol.json",
))

N.append(dict(
 id="judge-gtv-gate",
 title="Two-condition trigger to cut fixes",
 status="failed", date="2026-10-24",
 summary="Acting only when the fork test fired and the futures also spread more than holding cut fixes from 8.45 to 7.0 per episode, but time-outs stayed at 62.",
 question="Time-outs grew with the number of fixes (one approach fix delays the grasp by about 1.4 chunks). Requiring a second condition before acting might remove needless fixes.",
 setup=[
  "Pre-registered, 600 fresh episodes (23000-23599), 2x noise",
  "Trigger: fork test (3x margin) AND relative spread above its 70th percentile on safe decisions (threshold fixed beforehand)",
  "Primary: topples non-inferior and fewer time-outs",
 ],
 result="Topples 29 vs 28 (non-inferior); time-outs 62 vs 62 (p 0.57): failed. Fixes per episode 8.45 → 7.0; successes 473 vs 478.",
 learned="Removing about one fix in six did not reduce time-outs, so the second condition was not adopted.",
 numbers=[
  {"label": "Fixes per episode", "value": "8.45 → 7.0"},
  {"label": "Time-outs", "value": "62 vs 62"},
  {"label": "Topples", "value": "29 vs 28"},
 ],
 media=[], task="jenga",
 related=["judge-3x-margin", "act-timeouts", "judge-spread-barrier"],
 source="FINDINGS L473: gtv: gated trigger, closed loop; results/jenga/gtv_protocol.json",
))

N.append(dict(
 id="judge-lsf-step",
 title="Published latent filter, checking every step",
 status="partial", date="2026-10-24",
 summary="Checking safety every 0.2 s instead of once per chunk cut topples 27 → 13, but its safety actor knocked the red block over after extraction (39 vs 9).",
 question="The first re-implementation of the published latent safety filter checked safety once per 0.8 s chunk and barely helped. The published method checks every model step; was the infrequent check the reason it failed?",
 setup=[
  "Pre-registered development sweep, episodes 15000-15099, 2x noise",
  "Safety re-checked every model step (0.2 s)",
  "Selection rule picked threshold 0.70",
 ],
 result="Topples 27 → 13 of 99 with successes 66 → 63 (the chunk-level version never removed more than 4 of 27 without losing the task). But its safety actor acted on about 32 model steps per episode, half after the grasp, and knocked the red block over after extraction: 39 vs 9; strict successes 26 vs 58; time-outs 20 vs 1. As an early alarm its value flagged only 25-44% of topples at least 3 chunks ahead.",
 learned="Checking every step makes it work as a trigger, but its safety actor causes new failures. Training the value cautiously over noisy transitions came next.",
 numbers=[
  {"label": "Topples", "value": "27 → 13"},
  {"label": "Red-block falls after extraction", "value": "39 vs 9"},
  {"label": "Strict successes", "value": "26 vs 58"},
 ],
 media=[], task="jenga",
 related=["judge-lsf-build", "judge-lsf-stage2", "judge-h2h2-lsf"],
 source="FINDINGS L324: LSF re-audit, stage 1; L330 (alarm check)",
))

N.append(dict(
 id="judge-lsf-stage2",
 title="Published latent filter, faithful version",
 status="worked", date="2026-10-25",
 summary="With every-step checks and a value trained cautiously over 8 noisy transitions, the latent safety filter cut tuning topples 27 → 9 and raised successes 66 → 76.",
 question="It was suspected that the published filter's poor results were our implementation, not the method. This stage made it faithful: switch at every model step, and train the value pessimistically over 8 noisy imagined transitions.",
 setup=[
  "Offline gate first",
  "Development sweep, 99 episodes, pre-registered selection rule",
  "Same labelled topples as before",
 ],
 result="Gate passed (actor saturated 0.006%; value after its plan 0.84 vs hold 0.73; AUROC 0.83). Threshold 0.30 selected: topples 27 → 9, successes 66 → 76, strict successes 58 → 59; 7.9 actor overrides of about 203 model steps per episode. As an early alarm it stayed weak: 31% of topples flagged at least 3 chunks ahead at 11.3% safe alarms.",
 learned="The earlier failures were our implementation (switching rate, deterministic imagination). Done faithfully, the labelled baseline is strong; its strength is acting late and often at the model-step level, not warning early. On fresh episodes it later lost to sample picking (57 vs 24 topples).",
 numbers=[
  {"label": "Topples, tuning episodes", "value": "27 → 9"},
  {"label": "Successes, tuning episodes", "value": "66 → 76"},
  {"label": "Actor overrides per episode", "value": "7.9"},
 ],
 media=[],
 eq=r"a_t = \begin{cases} a_\pi & \text{if } V(\hat{z}_{t+1}) > \epsilon \\ \mu(z_t) & \text{otherwise} \end{cases}, \qquad \epsilon = 0.30",
 eq_note="\\hat{z}_{t+1} is the imagined next latent under the policy's command a_\u03c0, V the labelled reachability value (trained pessimistically over 8 noisy imagined transitions), \u03b5 the selected threshold and \u03bc the safety actor; checked every 0.2 s model step.",
 task="jenga",
 related=["judge-lsf-step", "judge-h2h3", "judge-lsf-pub"],
 source="FINDINGS L330: LSF stage 2 = the latent safety filter made faithful",
))

N.append(dict(
 id="judge-own1",
 title="Train the critic inside the world model?",
 status="info", date="2026-11-28",
 summary="Set aside: a replay test showed the world model itself over-reacts to small path changes, so a critic trained in it would inherit that.",
 question="The headline critic was trained in the real simulator. When a learned world model replaces the simulator for imagination, the critic nudges every world-model copy's moves on states it never saw. Training the critic inside the world model (as the Jenga latent CBF filter trained its value on world-model rollouts) would make critic and imagination share one physics.",
 setup=[
  "Diagnostic shadow test on replayed episodes: at critic-flagged checks where the world model saw a failing copy, the policy's move and each applied edit judged four ways with the same seeds",
  "World model with and without the critic inside imagination, simulator with and without it",
  "Two world models, 60 A-E and 60 clutter episodes",
  "Measured: wrong 'safe' calls (world model 0 of 8 copies failing, simulator 1 or more)",
 ],
 result="Applied edits the world model called safe: with the critic inside 173 (70 wrong, 40%), without it 98 (36 wrong, 37%). Inside imagination the critic's nudges cut failing copies by 2.1-3.0 of 8 in the world model but by only 0.1-1.0 in the simulator.",
 learned="Both contribute, but the world model's physics is the root: without the critic a world-model 'safe' is still wrong 37% of the time, and the model over-responds to small changes of the hand's path. Training the critic inside this model would inherit that, so fixing contact physics in the world model came first.",
 numbers=[
  {"label": "Wrong 'safe' calls, critic inside", "value": "70 of 173 (40%)"},
  {"label": "Wrong 'safe' calls, no critic", "value": "36 of 98 (37%)"},
  {"label": "Copies rescued by nudges", "value": "2.1-3.0 vs 0.1-1.0 of 8"},
 ],
 media=[], task="pnp_ae",
 related=["imagine-critic-in-imagination", "imagine-own7", "imagine-wm-replay"],
 source="protocol: state_filter_v2.wm_imagination.critic_in_imagination_test",
))
