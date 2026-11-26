# Related-work notes for the RSS 2027 Stage 1 abstract (2026-11-24)

The BibTeX is in `refs.bib`, which holds 83 entries. Every entry was checked against a primary source:
- the arXiv export API or the arXiv abstract page, for title, full author list, first-version date and the authors' venue comment;
- Crossref by DOI, for journals and for IEEE, RSS and AAAI venues and pages;
- a PMLR, NeurIPS or RSS proceedings page, where noted.

Rules used:
- Venues that come only from an arXiv comment ("Accepted at ...") are marked "(venue per arXiv comment)".
- Papers with no venue I could confirm are entered as `@misc` arXiv entries.
- Each paper's one-line summary is taken from its abstract. The exception is Sim2CBF, ManiDreams, LatentCBF and StressDream: for these the summaries come from full-paper reads recorded in the project memory, and ManiDreams was re-checked today.

**Our method, in short.** It has five parts:
- **(a) Critic.** A Q/V critic trained by SAC in a GPU simulator from generic task-free play on generated layouts. It uses one hand-written rule for irreversible resting-state change, with no task, no demonstrations and no human failure labels.
- **(b) Gate.** The critic gates each step: Q(s, policy move) > 0.9 V(s) passes.
- **(c) Imagined copies.** Otherwise, 8 noisy imagined physics copies roll the policy's own move about 2 s forward, and the worst copy decides.
- **(d) Edit.** A closed-loop trust-region edit of the policy's own next commands, with no backup or fallback policy.
- **(e) Adapter.** An online likelihood of the robot's own recent motion under candidate friction and mass, with copies drawn from the posterior.

---

## Closest 10 (ranked)

1. **Sim2CBF** (`knoedler2026sim2cbf`).
   - **Overlap:** an implicit CBF built from N=50 disturbance-sampled MuJoCo-Warp rollouts with a worst-case value. It is demonstrated on irreversible box toppling, including hardware. It is the closest single mechanism to our part (c).
   - **Difference:** the rollouts follow a hand-designed *backup* policy rather than the task policy's move, and the output is blended toward that backup. There is no learned critic, so it simulates at every step and nothing gates it. The failure function is hand-set per task, there is one object, the parameter range (mass) is fixed with no online adaptation, and there is no unseen-policy or clutter evaluation.
2. **ManiDreams** (`wang2026manidreams`).
   - **Overlap:** it uses the same "intuitive physics" framing and wraps any policy with m (about 8) perturbed simulator copies.
   - **Difference:**
     - it selects among N sampled candidate actions; it does not edit the policy's own command;
     - the constraint is a task-specific cage, not irreversibility;
     - copies are aggregated by mean and variance, not worst case;
     - there is no learned critic or gate;
     - the randomisation ranges are set by hand, and the paper lists this as a limitation, so there is no online posterior.
3. **Johansson et al. 2025** (`johansson2025safety`).
   - **Overlap:** a physics-simulator safety filter for a learned ACT policy under uncertain mass and friction. It proposes "probing actions" to narrow the parameter distribution, which is the closest prior to our adapter.
   - **Difference:**
     - it only accepts or rejects (fallback out of scope) and never edits commands;
     - it uses a probability-weighted factor of safety rather than worst case;
     - there is no learned critic or gate;
     - the probing is simulated by hand-setting a new distribution, with no likelihood or posterior from motion;
     - the evaluation is a single bimanual handover rollout.
4. **Learning to Nudge / DCBF** (`jin2026learning`).
   - **Overlap:** a learned object-centric tipping barrier trained on simulator-labelled interaction data from a naive policy. It transfers from 4 to 40 objects and edits the nominal action to the closest safe sample. It is the closest prior to our critic.
   - **Difference:** a hand-set tilt threshold, no imagination step, reaching only, and no unseen task policies.
5. **CAST / CAST-V** (`moroncelli2026certify`).
   - **Overlap:** steers frozen diffusion policies at runtime and estimates viability from M=4 model rollouts of the *policy's own continuation*. It is the closest prior on "imagine the policy's move".
   - **Difference:** a hand-specified barrier, selection among sampled chunks (no edit), no learned critic gate, no irreversibility notion, and no physics adaptation.
6. **LatentCBF** (`nakamura2026latentcbf`).
   - **Overlap:** the same minimal-edit CBF mechanics on a learned value, in DINO-WM latents.
   - **Difference:** it needs binary failure labels, trains its value with a safety-policy fallback, and has no imagined physics copies or online adaptation.
7. **UNISafe and Latent Safety Filters** (`seo2025uncertainty`, `nakamura2025generalizing`).
   - **Overlap:** HJ-reachability critics in a world-model latent that filter arbitrary policies against hard-to-model failures, including toppling.
   - **Difference:** failure labels, a fallback safety policy, no physics imagination, and no task-free play.
8. **TAIL-Safe** (`ahmed2026tailsafe`).
   - **Overlap:** a task-agnostic safety Q-function learned in a Gaussian-splat digital twin, with gradient steering of the imitation policy's action.
   - **Difference:** a different failure notion (visibility, recognizability, graspability), no imagination at decision time, and no physics adaptation.
9. **Statistical Model Predictive Shielding** (`bastani2021safe`).
   - **Overlap:** decides at runtime whether to override a learned policy by simulating forward.
   - **Difference:** it rolls out a *backup* policy, switches to it, and has no learned critic gate.
10. **Metacontrol** (`hamrick2017metacontrol`).
    - **Overlap:** a learned controller decides *how much to imagine* (how many model evaluations) per decision. It is the conceptual precedent for "a critic decides when to imagine".
    - **Difference:** it is about task optimisation (physics puzzles), not safety, and has no worst-case copies.

## Novelty threats

These papers claim the same combination or parts of it. Each item gives the evidence.

- **No paper found with the full combination.** I searched for these together: a critic from task-free play that gates imagination, worst case over noisy physics copies of the policy's own move, an edit of the policy's command with no fallback, and an online physics posterior. The searches below turned up nothing:
  - "safety filter manipulation learned critic gates physics simulation rollouts perturbed copies irreversible toppling";
  - "task-agnostic safety critic trained from play ... unseen policies";
  - "digital twin physics simulator safety shield VLA ... toppling";
  - "online physics parameter estimation safety filter ... simulation rollouts";
  - a sweep of November 2026 arXiv.
- **Partial threat (mechanism (c)): Sim2CBF, 17 Nov 2026.** Worst case over simulated disturbance rollouts, toppling, minimal deviation, hardware. It also argues that learned CBFs must be retrained when the model or failure set changes, which attacks our learned critic. *Defence:* the critic gate (simulate only when flagged), rolling out the policy's own move rather than a backup, a learned critic from play, many unseen layouts and policies, and the adapter.
- **Partial threat (framing): ManiDreams.** It already brands perturbed-simulator sampling as "intuitive physics" and wraps any policy with about 8 copies. Cite it before using "intuitive physics engine". *Defence:* see item 2 above (worst case vs mean, edit vs select, irreversibility vs cage, learned gate, online posterior).
- **Partial threat (adapter idea): Johansson et al. 2025.** It already pairs a simulation-based filter with uncertain mass and friction and "probing actions to reduce uncertainty". *Defence:* their reduction is hand-set; ours is a likelihood over the robot's own recent motion inside the closed-loop filter, measured over many episodes.
- **Conceptual precedent (critic gate): Hamrick et al. 2017 metacontrol.** It learned when and how much to imagine. Do not claim "deciding when to imagine" as new in itself; claim it for safety, with a play-trained critic.
- **Partial threat (critic from generic data): Learning to Nudge (DCBF).** A barrier learned from simulator-labelled interaction with a naive policy, transferring to larger clutter. *Defence:* play on generated layouts, irreversibility beyond tilt, our result that the critic alone is worse than the policy (imagination is necessary), and unseen BC and scripted policies.

## Items from the "already known" list: verification status

- **All titles, authors and arXiv IDs checked against arXiv**: ManiDreams, Sim2CBF, LatentCBF, LSF, UNISafe, AnySafe, Kim/Nakamura/Bajcsy, StressDream, Learning to Nudge, CAST-V, TAIL-Safe, SafeLoop, ContactGuard, VLA-FAIL, FOREWARN and V-GPS.
- **Two corrections:**
  - **V-GPS:** the first author is **Mitsuhiko Nakamoto**, not "Nakamura". The authors are Nakamoto, Mees, Kumar and Levine, and the venue is CoRL 2024 per the arXiv comment.
  - **FOREWARN:** arXiv lists the second author as "Ran Tian", while the RSS 2025 Crossref record lists "Thomas Tian". The bib uses the arXiv form.
- **Venues not confirmed on a primary source:**
  - Kim/Nakamura/Bajcsy (2510.06492) and ContactGuard (2608.13438) are said to be CoRL 2026 posters, but only a community paper list says so; their arXiv pages carry no venue. Both are entered as arXiv `@misc`.
  - IMBench and the SafeManip venue are not confirmed (SafeManip has no venue listed).
- **Venues confirmed:**
  - LatentCBF is L4DC 2026, PMLR 331:145-168 (PMLR page found via search).
  - AnySafe is ICRA 2026, pp. 13622-13629 (Crossref).
  - StressDream, VLA-FAIL and SCRIM are CoRL 2026, and SafeLoop is IROS 2026 (all from arXiv comments).
  - OopsieVerse is RSS 2026 (roboticsproceedings.org/rss22/p098).
- **SafeLIBERO** is real. It was introduced in the VLSA/AEGIS paper (`hu2025vlsa`, arXiv 2512.11891, IROS 2026 per the arXiv comment). **SafeManip** is real (arXiv 2605.12386). **real-is-sim** is real (ICRA 2026).
- **Not included:** "SafeLIBERO" as a separate paper, because no standalone paper exists. Hafner DreamerV3 and DeepReach were verified but left out as low relevance.

---

## 1. Safety filters, shielding and learned reachability foundations

- `ames2017control`: CBF-QP formulation for safety-critical control. *Diff:* analytic barrier on a known model; ours is a learned critic plus simulated copies. Verified via https://arxiv.org/abs/1609.06408 and https://doi.org/10.1109/TAC.2016.2638961
- `ames2019control`: CBF survey (theory and applications). *Diff:* background for the trust-region edit. Verified via https://arxiv.org/abs/1903.11199 and https://doi.org/10.23919/ECC.2019.8796030
- `bansal2017hamilton`: HJ reachability overview. *Diff:* grid or analytic HJ; ours approximates a reach-avoid style value by RL from play. Verified via https://arxiv.org/abs/1709.07523 and https://doi.org/10.1109/CDC.2017.8263977
- `hsu2024safety`: unified view of safety filters (monitor plus intervention). *Diff:* framework we instantiate, with a critic monitor, imagination as a second monitor, and an edit as the intervention. Verified via https://arxiv.org/abs/2309.05837 and https://doi.org/10.1146/annurev-control-071723-102940
- `fisac2019bridging`: discounted safety Bellman equation for learning HJ values with RL. *Diff:* the basis of our critic, but with a hand-written irreversibility margin from task-free play. Verified via https://doi.org/10.1109/ICRA.2019.8794107 (no arXiv version found)
- `hsu2021safety`: reach-avoid RL with guarantees. *Diff:* same family of learned value; ours adds imagination and an edit without a fallback. Verified via https://arxiv.org/abs/2112.12288 and https://doi.org/10.15607/RSS.2021.XVII.077
- `hsu2023sim`: Sim-to-Lab-to-Real, a shielded RL with a learned safety critic and backup policy, plus generalization bounds. *Diff:* backup-policy shielding; ours has none. Verified via https://arxiv.org/abs/2201.08355 and https://doi.org/10.1016/j.artint.2022.103811
- `hsu2023isaacs`: adversarial actor-critic for a safety value under disturbances (L4DC 2023, venue per arXiv comment). *Diff:* worst case is learned in the critic; ours is worst case over imagined copies at decision time. Verified via https://arxiv.org/abs/2212.03228
- `alshiekh2018safe`: shielding RL with a synthesized safety automaton. *Diff:* discrete known model. Verified via https://arxiv.org/abs/1708.08611 and https://doi.org/10.1609/aaai.v32i1.11797
- `wabersich2021predictive`: predictive safety filter via MPC with a backup. *Diff:* model-based with a known model class; ours uses rough simulator copies plus an online posterior. Verified via https://arxiv.org/abs/1812.05506 and https://doi.org/10.1016/j.automatica.2021.109597
- `bastani2021safe`: statistical model predictive shielding; forward-simulates a backup policy to decide when to override. *Diff:* see Closest #9. Verified via https://doi.org/10.15607/RSS.2021.XVII.026
- `chen2021backup`: backup CBFs. *Diff:* needs a backup controller; ours explicitly has none. Verified via https://doi.org/10.1109/CDC45484.2021.9683111
- `thananjeyan2021recovery`: Recovery RL, a learned safety critic from offline data that switches to a recovery policy. *Diff:* switching to a recovery policy, plus constraint labels. Verified via https://arxiv.org/abs/2010.15920 and https://doi.org/10.1109/LRA.2021.3070252
- `srinivasan2020learning`: SQRL, a task-agnostic safety critic pre-trained and then transferred to new tasks. *Diff:* closest "pre-trained generic safety critic" idea, but used only to constrain RL fine-tuning, with no imagination and no unseen external policies. Verified via https://arxiv.org/abs/2010.14603

## 2. Latent and world-model safety filters; simulator-in-the-loop filters

- `nakamura2025generalizing`: LSF, latent HJ reachability in a world model for hard-to-model failures. *Diff:* failure labels plus a fallback safety policy. Verified via https://arxiv.org/abs/2502.00935 and https://doi.org/10.15607/RSS.2025.XXI.113
- `seo2025uncertainty`: UNISafe, an uncertainty-aware latent safety filter (avoids world-model out-of-distribution regions). *Diff:* labels plus a fallback; uncertainty comes from the world model, not physics copies. Verified via https://arxiv.org/abs/2505.00779
- `nakamura2026latentcbf`: smooth latent CBF via gradient penalties. *Diff:* Closest #6. Verified via https://arxiv.org/abs/2511.18606 and https://proceedings.mlr.press/v331/nakamura26a.html
- `agrawal2026anysafe`: latent safety filter adapted at runtime via constraint parameterization. *Diff:* adapts the *constraint*, not the physics. Verified via https://arxiv.org/abs/2509.19555 and https://doi.org/10.1109/ICRA57385.2026.11696562
- `kim2025how`: tests how well latent world models capture partially observable safety constraints. *Diff:* motivates our Stage 2 world-model risk; label-based. Verified via https://arxiv.org/abs/2510.06492
- `zhou2025dinowm`: DINOv2-feature world model for zero-shot planning. *Diff:* candidate Stage 2 world model. Verified via https://arxiv.org/abs/2411.04983 and https://proceedings.mlr.press/v267/zhou25t.html (PMLR page found via search)
- `huang2024safedreamer`: safe RL with Dreamer world models (ICLR 2024, venue per arXiv comment). *Diff:* trains a constrained policy; not a filter for external policies. Verified via https://arxiv.org/abs/2307.07176
- `thomas2021safe`: safe RL by imagining near-future unsafe states with a learned model (NeurIPS 2021, venue per arXiv comment). *Diff:* imagination shapes training; ours runs at deployment on unseen policies. Verified via https://arxiv.org/abs/2202.07789
- `cao2026when`: adaptive latent safety filter that calibrates for world-model error. *Diff:* relevant to our "rough imagination" claim and to the Stage 2 world model. Verified via https://arxiv.org/abs/2609.34300
- `knoedler2026sim2cbf`: Closest #1. Verified via https://arxiv.org/abs/2611.22954
- `wang2026manidreams`: Closest #2. Verified via https://arxiv.org/abs/2603.18336 and https://arxiv.org/html/2603.18336v2
- `johansson2025safety`: Closest #3. Verified via https://arxiv.org/abs/2509.12674 and https://arxiv.org/html/2509.12674
- `jin2026learning`: Closest #4. Verified via https://arxiv.org/abs/2601.02686
- `moroncelli2026certify`: Closest #5. Verified via https://arxiv.org/abs/2611.19047
- `ahmed2026tailsafe`: Closest #8. Verified via https://arxiv.org/abs/2605.01195
- `esteban2026surprising`: risk-aware (average, optimistic, pessimistic) domain randomization for contact-rich sampling MPC. *Diff:* evidence on how aggregation over randomized models matters; supports our worst-case choice and ablation. Verified via https://arxiv.org/abs/2605.03290
- `fromm2016physics`: damage-aware manipulation planning by simulating scene dynamics (avoids toppling and dropping). *Diff:* offline planning with one nominal simulation; no learned gate, no filter of an external policy. Verified via https://arxiv.org/abs/1603.00652 (IROS 2016 pp. 915-922 per arXiv journal-ref)
- `dogar2012physics`: physics-based grasp planning through clutter (pushing other objects aside). *Diff:* planner, not a safety layer. Verified via https://doi.org/10.15607/RSS.2012.VIII.008
- `liu2026simpact`: builds a physics simulator from one RGB-D image so a VLM can test actions before acting (CVPR 2026, venue per arXiv comment). *Diff:* simulation for planning by a VLM, not a safety filter; supports Stage 2 real-to-sim. Verified via https://arxiv.org/abs/2512.05955

## 3. Intuitive physics and mental simulation

- `battaglia2013simulation`: the intuitive physics engine, i.e. noisy probabilistic simulation explains human judgements of tower stability. *Diff:* our copies are a robot-side instance of this. Verified via https://doi.org/10.1073/pnas.1306572110
- `smith2013sources`: perceptual and dynamics noise in intuitive physics. *Diff:* motivates our perception- and execution-noise copies. Verified via https://doi.org/10.1111/tops.12009
- `ullman2017mind`: game engines as a model of intuitive physics. *Diff:* conceptual framing (approximate, rough simulation suffices). Verified via https://doi.org/10.1016/j.tics.2017.05.012
- `hamrick2019analogues`: review of mental simulation analogues in deep learning. *Diff:* framing for "when to imagine". Verified via https://doi.org/10.1016/j.cobeha.2018.12.011
- `hamrick2017metacontrol`: Closest #10 (ICLR 2017, venue per arXiv comment). Verified via https://arxiv.org/abs/1705.02670
- `allen2020rapid`: noisy simulation supports rapid trial-and-error physical reasoning (Tools game). *Diff:* sample-simulate-update loop in humans; we use it for safety. Verified via https://doi.org/10.1073/pnas.1912341117 and https://arxiv.org/abs/1907.09620
- `zhou2023mental`: counterfactual simulation of physical support in Jenga-like towers. *Diff:* human cognition, not control. Verified via https://doi.org/10.1037/xge0001392
- `lerer2016learning`: learned prediction of block-tower falls. *Diff:* learned stability classifier from labelled sims; ours imagines the actual move. Verified via https://arxiv.org/abs/1603.01312 and https://proceedings.mlr.press/v48/lerer16.html
- `groth2018shapestacks`: vision-based stability prediction for stacking (ECCV 2018, venue per arXiv comment). *Diff:* same as above. Verified via https://arxiv.org/abs/1804.08018
- `janner2019reasoning`: object-oriented learned physics for planning block stacking (ICLR 2019, venue per arXiv comment). *Diff:* learned model for task planning, not safety. Verified via https://arxiv.org/abs/1812.10972
- `fazeli2019see`: Jenga playing with vision and touch via hierarchical learned models. *Diff:* a task-specific skill; ours is a task-agnostic filter. Verified via https://doi.org/10.1126/scirobotics.aav3123

## 4. Side effects and irreversibility

- `amodei2016concrete`: names "avoiding negative side effects" as an open problem. Verified via https://arxiv.org/abs/1606.06565
- `krakovna2018penalizing`: relative-reachability side-effect penalty. *Diff:* penalty inside the RL objective over known states; ours is a runtime filter on physical resting-state change. Verified via https://arxiv.org/abs/1806.01186
- `krakovna2020avoiding`: side effects via future-task value (NeurIPS 2020, venue per arXiv comment). *Diff:* same as above. Verified via https://arxiv.org/abs/2010.07877
- `eysenbach2018leave`: a reset policy's value detects irreversible states and aborts. *Diff:* closest early "irreversibility value"; it uses an abort/reset rather than an edit, and is learned per task. Verified via https://arxiv.org/abs/1711.06782 (ICLR 2018 confirmed via iclr.cc/virtual/2018/poster/118 from search)
- `grinsztajn2021there`: self-supervised reversibility estimation from temporal order. *Diff:* label-free reversibility, but no physics imagination or external-policy filtering. Verified via https://arxiv.org/abs/2106.04480 and https://papers.nips.cc/paper_files/paper/2021/hash/0e98aeeb54acf612b9eb4e48a269814c-Abstract.html
- `xie2022when`: PAINT, which predicts irreversible states to ask for help in reset-free RL (NeurIPS 2022, venue per arXiv comment). *Diff:* requires irreversibility labels and is used for training, not deployment. Verified via https://arxiv.org/abs/2210.10765

## 5. Failure prediction, runtime monitoring and policy steering

- `agia2024unpacking`: Sentinel, a runtime monitor for generative policies (consistency plus VLM progress) (CoRL 2024, venue per arXiv comment). *Diff:* detects; does not intervene by editing; no physics. Verified via https://arxiv.org/abs/2410.04640
- `xu2025can`: FAIL-Detect, failure detection without failure data. *Diff:* a detector only; task-specific success data. Verified via https://arxiv.org/abs/2503.08558 and https://doi.org/10.15607/RSS.2025.XXI.073
- `romer2025failure`: FIPER, failure prediction at runtime for generative policies (NeurIPS 2025, venue per arXiv comment). *Diff:* same as above. Verified via https://arxiv.org/abs/2510.09459
- `gu2025safe`: SAFE, multitask failure detection for VLAs (NeurIPS 2025, venue per arXiv comment). *Diff:* trained on policy rollouts with success and failure labels. Verified via https://arxiv.org/abs/2506.09937
- `ren2023robots`: conformal prediction for when LLM planners should ask for help (CoRL 2023, venue per arXiv comment). *Diff:* semantic uncertainty, not physical. Verified via https://arxiv.org/abs/2307.01928
- `seligmann2026vlafail`: efficient failure detection for finetuned VLAs (CoRL 2026, venue per arXiv comment). *Diff:* detector, no world model. Verified via https://arxiv.org/abs/2606.21386
- `zheng2026contactguard`: frozen latent world model plus a labelled probe for pre-contact monitoring. *Diff:* abort only, with labels. Verified via https://arxiv.org/abs/2608.13438
- `lou2026safeloop`: risk-aware rollback wrapper for VLAs (IROS 2026, venue per arXiv comment). *Diff:* supervised hazard predictor, retreat rather than edit. Verified via https://arxiv.org/abs/2609.26313
- `ciftci2026where`: SCRIM, state criticality as the worst-case value drop under action perturbation (CoRL 2026, venue per arXiv comment). *Diff:* a sensitivity notion akin to our irreversible fragility, used for imitation learning data. Verified via https://arxiv.org/abs/2610.17709
- `seo2026stressdream`: steers video world models toward worst-case futures to evaluate and improve policies (CoRL 2026, venue per arXiv comment). *Diff:* offline, with a VLM and per-task prompt; not a runtime filter. Verified via https://arxiv.org/abs/2606.00267
- `nakamoto2024steering`: V-GPS, value-guided re-ranking of generalist-policy samples (CoRL 2024, venue per arXiv comment). *Diff:* a task value from offline RL, selection not edit, no safety. Verified via https://arxiv.org/abs/2410.13816
- `kwok2025robomonkey`: test-time sampling plus a learned verifier for VLAs. *Diff:* same as above. Verified via https://arxiv.org/abs/2506.17811 and https://proceedings.mlr.press/v305/kwok25a.html
- `wu2025foresight`: FOREWARN, a world model plus VLM to steer among policy samples. *Diff:* semantic selection with a VLM; not physics or irreversibility. Verified via https://arxiv.org/abs/2502.01828 and https://doi.org/10.15607/RSS.2025.XXI.076
- `wang2025inference`: inference-time policy steering via human interaction. *Diff:* human-specified steering. Verified via https://arxiv.org/abs/2411.16627 and https://doi.org/10.1109/ICRA55743.2025.11127931

## 6. Online physics adaptation, system identification and real-to-sim

- `ramos2019bayessim`: likelihood-free posterior over simulator parameters. *Diff:* closest to our adapter's posterior over friction and mass, but used offline for domain randomization, not inside a safety filter. Verified via https://arxiv.org/abs/1906.01728 and https://doi.org/10.15607/RSS.2019.XV.029
- `possas2020online`: Online BayesSim, which interleaves parameter inference and policy improvement. *Diff:* used for policy learning, not runtime safety. Verified via https://doi.org/10.1109/IROS45743.2020.9341401
- `heiden2022probabilistic`: parameter posterior via parallel differentiable simulation. *Diff:* same as above. Verified via https://arxiv.org/abs/2109.08815 and https://doi.org/10.1109/ICRA46639.2022.9812293
- `tiboni2023dropo`: offline domain randomization fit by likelihood of real trajectories. *Diff:* offline, for training. Verified via https://arxiv.org/abs/2201.08434 and https://doi.org/10.1016/j.robot.2023.104432
- `chebotar2019closing`: SimOpt, adapting the randomization distribution with real rollouts. Verified via https://arxiv.org/abs/1810.05687 and https://doi.org/10.1109/ICRA.2019.8793789
- `mehta2020active`: Active domain randomization. Verified via https://arxiv.org/abs/1904.04762 and https://proceedings.mlr.press/v100/mehta20a.html
- `yu2017preparing`: UP-OSI, online system identification feeding a universal policy. *Diff:* adapts the policy; ours adapts the imagination of a filter. Verified via https://arxiv.org/abs/1702.02453 and https://doi.org/10.15607/RSS.2017.XIII.048
- `kumar2021rma`: RMA, which infers extrinsics from recent state-action history. *Diff:* the same "adapt from recent motion" signal, used for a policy. Verified via https://arxiv.org/abs/2107.04034 and https://doi.org/10.15607/RSS.2021.XVII.011
- `memmel2024asid`: active exploration for system identification in manipulation. *Diff:* deliberate probing before the task; ours is passive, from the policy's own motion. Verified via https://arxiv.org/abs/2404.12308 (ICLR 2024 per proceedings.iclr.cc, found via search)
- `torne2024reconciling`: RialTo, real-to-sim-to-real digital twins for robust manipulation. *Diff:* Stage 2 real-to-sim path. Verified via https://arxiv.org/abs/2403.03949 and https://doi.org/10.15607/RSS.2024.XX.015
- `abouchakra2026realissim`: real-is-sim, a dynamic digital twin synchronized with the real scene. *Diff:* same as above. Verified via https://arxiv.org/abs/2504.03597 and https://doi.org/10.1109/ICRA57385.2026.11697400
- `wang2026phys2real`: VLM physical priors fused with interactive online estimation for sim-to-real pushing (ICRA 2026, venue per arXiv comment). *Diff:* online estimation for a task policy, not a filter. Verified via https://arxiv.org/abs/2510.11689

## 7. Play, clutter and safety benchmarks

- `lynch2020learning`: learning latent plans from teleoperated play. *Diff:* their play is human data for a task policy; ours is generated task-free play for a safety critic. Verified via https://arxiv.org/abs/1903.01973 and https://proceedings.mlr.press/v100/lynch20a.html
- `yin2026playworld`: robot world models learned from autonomous play. *Diff:* relevant to the Stage 2 world model; not a filter. Verified via https://arxiv.org/abs/2603.09030
- `balaji2026oopsieverse`: damage-aware simulation benchmark for manipulation. *Diff:* a benchmark; possible second testbed. Verified via https://arxiv.org/abs/2606.31993 and https://roboticsproceedings.org/rss22/p098.html (from search)
- `huang2026safemanip`: LTL-based temporal-safety benchmark for VLAs in RoboCasa. Verified via https://arxiv.org/abs/2605.12386
- `hu2025vlsa`: VLSA/AEGIS, a CBF safety layer for VLAs that introduces the SafeLIBERO benchmark (IROS 2026, venue per arXiv comment). *Diff:* collision-avoidance CBF with VLM constraint extraction; no physics imagination. Verified via https://arxiv.org/abs/2512.11891

## 8. Policy-agnostic safety for robot foundation models

- `zhang2025safevla`: safety alignment of VLAs via constrained RL (NeurIPS 2025, venue per arXiv comment). *Diff:* retrains the policy; ours wraps it unchanged. Verified via https://arxiv.org/abs/2503.03480
- `sermanet2025generating`: generated robot constitutions and the ASIMOV semantic-safety benchmark. *Diff:* semantic rules; ours covers physical irreversibility. Verified via https://arxiv.org/abs/2503.08663
