# RSS 2027 Stage 1 extended abstract: outline (2026-11-24)

Due **Dec 4, 23:59 AoE** (Dec 5 ~07:59 EST). 5 pages of content + 1 of references, double-blind, no supplementary material.
Judged on the value of the hypothesis and the feasibility of the conclusion; experiments may be preliminary.
The Stage 2 plan (section 6) seeds the Extension Charter (Feb 26); final paper Apr 16, 8 pages.

## Thesis (one line)
A critic learned once from task-free play decides *when* to imagine, and a handful of rough, noisy imagined futures decide *what* is safe:
together they keep unseen policies in unseen scenes from irreversible damage, and the imagination can adapt its physics online from the
robot's own motion.

## Wording rules
- "irreversible fragility" in full, never shortened.
- Do not claim "label-free" (the topple / fall rule is hand-written). Say "no task, demonstrations or human failure labels".
- "intuitive physics engine": cite Battaglia 2013 and ManiDreams before using it.
- No safety-policy fallback anywhere; the filter only edits the policy's own command.

## Hypotheses and evidence
Numbers are failures (v2) per 1000 episodes; development seeds 140000-140199 unless marked fresh (180000+, pnp_protocol final_fresh_seeds).

| | Hypothesis | Evidence so far | Figure / table |
|---|---|---|---|
| H1 | One filter, learned once from generic play, protects unseen policies in unseen scenes without costing task success | **fresh seeds 180000+:** scripted policy A-E 254 -> 39, clutter 261 -> 85; BC policy (never seen) 171 -> 20, 247 -> 61; successes up in all four; 50 held-out layouts 198 -> 58; scanned jars / bottles 250 -> 68; successes unchanged or up | Table 1; Fig. 1 (pipeline + Fig. B boundary) |
| H2 | Imagination decides what is safe; the critic only decides when to imagine | critic only 299 (worse than the policy's 268); imagining at every check 34 at 3.7x the rollouts; 4 copies = 8 copies (44 vs 39), 2 copies 61; worst copy beats majority (50) and split (219) | Fig. compute |
| H3 | Rough imagination is enough; optimistic errors are what hurt | 4 ms step: no loss; mass / friction errors keep 50-95% of the protection; heights x0.8 keep 56% (A-E) / 11% (clutter): shorter imagined neighbours leave clearance that does not exist, the copies clear the move; neighbour positions 1 cm off keep 54% | Fig. robust (a); video |
| H4 | The imagination can adapt from the robot's own motion | real world slippery / heavy, filter not told: the posterior adapter closes 52-80% of the gap between nominal and true physics; costs little when nothing is wrong (A-E 55 vs 39, clutter 79 vs 83) | Fig. robust (b) |

## Sections (page budget)
1. **Introduction (0.75 p).** Intuitive physics engine idea (Battaglia 2013): a few rough simulations. Gap: filters need failure labels,
   task-specific value functions or exhaustive rollouts. Thesis. Contributions (method; one filter across policies / scenes / objects;
   when rough imagination breaks and how adaptation fixes it; Stage 2 plan to latent state).
2. **Related work (0.5 p).** Only direct: Sim2CBF (worst case over disturbance rollouts of a backup policy), ManiDreams (sample-predict-
   constrain), LSF / UNISafe / LatentCBF (latent reachability, labelled failure classifiers), StressDream, Learning to Nudge.
   One line each on what differs.
3. **Method (1.25 p).** Irreversible fragility (discrete resting-state change). Critic trained from generic play on generated layouts
   (no task, demonstrations or human failure labels). Filter: critic gate Q > 0.9 V; 8 noisy imagined copies (perception + execution
   error), worst copy; closed-loop trust-region edit of the policy's next commands; no fallback. Adapter: likelihood of the robot's own
   recent motion under candidate physics; copies drawn from the posterior.
4. **Experiments (2 p).** Setup (layouts A-E, clutter t0-t4, held-out h00-h49, jars; scripted and BC policies; 1000 episodes per arm,
   paired McNemar). H1 table; H2 compute figure; H3 / H4 robustness figure; one mechanism paragraph each (critic false alarms vetoed by
   the copies; optimistic heights; adapter identifies physics by the end of the grasp).
5. **Preliminary evidence in a learned latent (0.25 p).** Jenga paragraph (below).
6. **Stage 2 plan (0.25 p).** See below.

## Jenga paragraph (draft)
*Preliminary evidence that the check runs in a learned latent.* On a three-block extraction task, a setting similar to LSF's manipulation
benchmark, we applied the same principle with a learned image world model (DINOv2 features): the policy's own move is checked against a
value of irreversible fragility learned without human failure labels, and edited by gradient through the world model and value, with no
safety-policy fallback. In a pre-registered comparison on 600 paired episodes at 2x execution noise, this value let 25 neighbours
topple, against 73 for a value trained on labelled failures inside the same filter, at equal task success (473 vs 476).
Source: FINDINGS LCBFJ1 (fxnf vs lcbfnf). Do NOT quote TO2x's 95 -> 13: that run used the safety-actor fallback. Gap: no policy-alone arm on
these 600 episodes (a cheap local run would add it).

## Stage 2 plan (proposed Extension Charter)
1. **Latent state.** Replace privileged state with a learned world model on vision (+ force / proprioception); the state filter is the
   teacher and yardstick for the latent student. Jenga (section 5) is the template; apply LatentCBF's lessons (smooth margin, value trained
   on the task policy's own actions) if the value flattens.
2. **Realistic adaptation.** Continuous physics parameters, candidates that never match the truth exactly, per-object parameters, then in
   the latent.
3. **Small real-robot study.** Franka Panda, jars / bottles next to fragile neighbours, policy alone vs filter, 20-50 trials.
Optional if time allows: task transfer (push-to-goal, stack-on-neighbour); layout scaling curve with the 200k-update critics.

## Figures
- Fig. 1 v2 (2026-11-27, eval/paper_fig1v2.py; clean renders via eval/paper_render.py): layout B seed 140002, side view (azimuth 90, no occlusion). (a) policy alone vs filter at 6.2 s and the end; (b) two lanes, short labels, orthogonal arrows: 1 when to imagine (now -> critic -> "Q(s,a_pi) > 0.9 V(s) ?" -> yes: robot); 2 what is safe (no: imagine -> copies of a_pi, 7 of 8 fail -> "edit the move": to-scale side-view schematic of the held block now / after a_pi (into the neighbour's base) / after the edit (clear) -> copies of the edit, 0 of 8 -> send the edit). Copies: eval/paper_copies.py (copies_B_140002.*). Fig. 2 (robust) one column since 2026-11-27.
- Task strip (2026-11-27, eval/paper_tasks.py, Fig. tasks at the top of Experiments; labels "Clutter scenes" / "Dense clutter", no A-E per user): generic play (c004) | A-E (E) | clutter (t3) | held-out (h17) | scanned containers (j00) | block extraction (latent preview); states in results/pnp/paper_figs/task_states.npz.
- Fig. A (one column, eval/paper_figA.py, added 2026-11-26; block cartoon inset 2026-11-27): simulator outcome map + C10g's flags (68% forward, 0% fall-back, 0 false alarms).
- Fig. 2: results/pnp/paper_figs/fig_robust.pdf (H3 + H4).
- Fig. 3: results/pnp/paper_figs/fig_compute.pdf (H2).
- Table 1: H1 on fresh seeds (results/pnp/final_fresh.json), with successes.

## To do
- [x] Fresh-seed headline (Rorqual ff_*) -> Table 1: replicates.
- [x] Adapter final numbers -> Fig. 2 regenerated.
- [x] Policy-alone run on the LCBFJ1 Jenga episodes.
- [x] First full draft (paper/rss2027/main.tex), related work pending the literature search.
- [x] Jenga policy-alone numbers: 110 topples / 448 v4 at 2x (outcome_audit_pa_2x.json); in section 5.
- [x] No-play-starts ablation (C10s0) ties C10g: one sentence in Method.
- [x] 'What the critic learns from play' paragraph (Fig. A numbers + topple direction 1 of 474). Fig. A added on the user's OK.
- [ ] After submission: orientation step 1 (policy rotates wrist yaw, filter edits xyz only).
- [x] Read-through 2026-11-26: abstract no longer calls held-out / jars 'fresh seeds'; critic-only claim limited to A-E; Battaglia + ManiDreams cited before 'intuitive physics engine', Hamrick for when to simulate; V = Q(s, mu(s)) and the worst-case-over-perception gate stated; 180 play episodes per layout (was 2000); 90-180 rollouts (was 150-180); C10m sentence removed (side comparison); critic blind-spot limitation; abbrvnat footnotesize refs (fits 5 + 1 pages).
- [x] Supervisor revision 2 (2026-12-02): his tracked edits kept (fixes: Hamrick, "screen", grammar); 24 comments addressed: Fig. 1 split into fig1a (episode, one column) + fig1b (the filter at one decision, steps 1-3 = Method subsections; eval/paper_fig1v3.py, same recorded states); Method rewritten so every term/symbol is defined at first use (move a_pi, m <= H, privileged state, black-box pi, F(s), Q / V / mu, transition vs copy, perception draw, beta as a discrete-time CBF decay, flagged, T_c / T_h, s_k^end, candidate a, Adam path); "Play supplies scenes more than states" cut; Branching Fidelity workshop paper cited (intro); still 5 + 1 pages.
