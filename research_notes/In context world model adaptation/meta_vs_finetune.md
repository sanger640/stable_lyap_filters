# When gradient-based meta-learning (MAML / Reptile) beats pretraining + fine-tuning, and when it does not, for robot dynamics / world models

Scope note: verified = I read the abstract or full text in this session (arXiv abstract page, arXiv API record, or PDF text). Items marked "(not re-fetched)" are well-known papers whose IDs and claims I am confident of but did not open in this session; treat them as lower confidence.

## Q1. Is a meta-learned initialisation mostly feature reuse, and do strong pretrained baselines match meta-learning?

### Takeaway
Yes. The best-known analyses find that MAML's inner loop barely changes the network body (only the head moves), that freezing the body at test time costs ~0-2 accuracy points, and that a plain pretrained embedding + linear head or standard fine-tuning matches or beats meta-learning on few-shot benchmarks, especially with deeper backbones and under domain shift. The largest controlled comparison (21 benchmarks) finds effect sizes below "small" in either direction.

### Cited Findings
- Raghu, Raghu, Bengio, Vinyals, "Rapid Learning or Feature Reuse? Towards Understanding the Effectiveness of MAML", ICLR 2020, arXiv:1909.09157: conclude "feature reuse is the dominant factor"; test-task performance is "entirely determined by the quality of the learned features" — [arXiv](https://arxiv.org/abs/1909.09157)
- Same paper, Table 1 (MiniImageNet, freezing layers at test time so no inner-loop update to the body): 5-way 1-shot 46.9 (no freezing) vs 46.3 (all four conv layers frozen); 5-way 5-shot 63.1 vs 61.0. "Even when freezing all layers in the network body, performance hardly changes" — [PDF](https://arxiv.org/pdf/1909.09157)
- Same paper, Fig. 2: CCA similarity of body representations before vs after inner-loop adaptation > 0.9; head < 0.5 (CKA agrees) — [PDF](https://arxiv.org/pdf/1909.09157)
- Same paper, Table 2/ANIL (inner loop on the head only): 46.7 (1-shot) and 61.5 (5-shot) vs MAML 46.9 / 63.1; comparable RL returns. NIL (no head, no inner loop at test time, nearest-neighbour on features): 48.0 / 62.2 — [PDF](https://arxiv.org/pdf/1909.09157)
- Chen et al., "A Closer Look at Few-shot Classification", ICLR 2019, arXiv:1904.04232: a modified baseline is competitive with SOTA on miniImageNet and CUB; deeper backbones "significantly reduce the performance differences among methods"; under realistic cross-domain shift, a baseline with standard fine-tuning compares favourably to SOTA few-shot methods — [arXiv](https://arxiv.org/abs/1904.04232)
- Tian, Wang, Krishnan, Tenenbaum, Isola, "Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need?", arXiv:2003.11539 (published ECCV 2020; venue not shown on the arXiv page): a supervised/self-supervised representation + linear classifier outperforms SOTA few-shot methods; self-distillation adds more — [arXiv](https://arxiv.org/abs/2003.11539)
- Dhillon, Chaudhari, Ravichandran, Soatto, "A Baseline for Few-Shot Image Classification", arXiv:1909.02729 (ICLR 2020): fine-tuning a cross-entropy-trained network (transductively) beats SOTA on Mini-ImageNet, Tiered-ImageNet, CIFAR-FS, FC-100 with the same hyperparameters; authors use it "to highlight limitations of current benchmarks and few-shot protocols" — [arXiv API record](https://arxiv.org/abs/1909.02729)
- Wang, Zhao, Li, "Bridging Multi-Task Learning and Meta-Learning", ICML 2021, arXiv:2106.09017: MTL and a class of gradient-based meta-learning share the same optimisation formulation; for over-parameterised networks of sufficient depth their learned predictors are close on unseen tasks; MTL competitive with SOTA GBML on few-shot benchmarks and ~an order of magnitude faster on mini-ImageNet — [arXiv](https://arxiv.org/abs/2106.09017)
- Mandi, Abbeel, James, "On the Effectiveness of Fine-tuning Versus Meta-reinforcement Learning", arXiv:2206.03271: on vision-based Procgen, RLBench, Atari with genuinely novel test tasks, multi-task pretraining + fine-tuning "performs equally as well, or better" than meta-RL, and is simpler and cheaper (venue: I believe NeurIPS 2022, not confirmed on the arXiv page) — [arXiv](https://arxiv.org/abs/2206.03271)
- Miranda, Goyal, Yu, Wang, Koyejo, "Is Pre-training Truly Better Than Meta-Learning?", arXiv:2306.13841 (listed at ICML 2023 on icml.cc): 21 few-shot benchmarks, 196 models; pretraining + head-only fine-tune (L-BFGS on frozen features) vs first-order MAML (5/10 inner steps), same architectures. Overall "no statistical difference"; low-diversity datasets favour pretraining (Cohen's d ≈ 0.10), high-diversity datasets favour MAML (d ≈ −0.11), both below the 0.2 "small" threshold; iteration counts were not matched (e.g. 600k PT vs 160k FO-MAML iterations) — [arXiv HTML](https://arxiv.org/html/2306.13841v2); [ICML listing](https://icml.cc/virtual/2023/26924)
- Follow-up (Selva, arXiv:2501.08506) reports meta-learning accuracy correlates more strongly with data diversity than pretraining (12 visual datasets) — [arXiv](https://arxiv.org/pdf/2501.08506) (search snippet only; not read in full)
- Triantafillou et al., Meta-Dataset, arXiv:1903.03096 (ICLR 2020): proposes baselines "for quantifying the benefit of meta-learning"; known (not re-fetched in detail) for finding non-episodic fine-tuning baselines competitive — [arXiv API record](https://arxiv.org/abs/1903.03096)

### Inferences
- A Reptile initialisation of a world model is, by this evidence, mostly a good feature extractor. If the plain pretrained model was trained on the same multi-scene data, it likely learned similar features (Wang et al. 2021 predicts the two solutions are close for deep over-parameterised nets), so equal downstream results are the expected outcome, not a bug.
- The benefit of meta-learning in these studies shows up, when at all, only in the few-shot, few-step regime and on high-diversity task sets — not as a lasting gap after long fine-tuning.

### Gaps
- No study found that does the Raghu-style freezing / CCA analysis on a dynamics or world model (as opposed to classifiers). Doing it in-house (CKA between pre/post-adaptation features per layer) would directly test whether the scene-specific change lives in the head.

## Q2. Reptile specifics: inner-loop length, step size, and why long test-time fine-tuning washes out the initialisation

### Takeaway
Reptile's update = (joint-training gradient) + (a term that aligns gradients across minibatches of the same task), and the second term's weight grows with inner step size × inner steps (αk) and is only valid for small αk. With k=1 it is exactly joint training. The init is optimised for "be good after ~k small steps"; nothing in the objective makes it better after thousands of steps, and meta-optimisation over short horizons is known to be biased.

### Cited Findings
- Nichol, Achiam, Schulman, "On First-Order Meta-Learning Algorithms", arXiv:1803.02999: Reptile "moves the initialization towards the trained weights on that task"; with a single inner step (k=1) "this algorithm corresponds to stochastic gradient descent on the expected loss", i.e. joint training; Reptile is "so similar to joint training" — [arXiv](https://arxiv.org/abs/1803.02999); PDF §3, §5
- Same paper, Taylor analysis: E[g_Reptile] = 2·AvgGrad − α·AvgGradInner + O(α²) for k=2 (MAML: AvgGrad − 2α·AvgGradInner). AvgGrad drives toward the joint-training minimum; AvgGradInner "maximizes the inner product between the gradients on different minibatches from the same task", so a step on one batch helps another. For general k the ratio of the AvgGradInner coefficient to AvgGrad "increases linearly with both the stepsize α and the number of iterations k"; ordering MAML > FOMAML > Reptile; "the Taylor series approximation only holds for small αk" — [PDF](https://arxiv.org/pdf/1803.02999)
- Same paper, sine-regression case study: meta-learning helps *by design* there because the average task function is zero, so joint training learns the useless zero function — i.e. meta-learning wins when tasks cannot be averaged — [PDF](https://arxiv.org/pdf/1803.02999) §4
- Same paper, ablation: "using only the first gradient g1 is quite ineffective, since it amounts to optimizing the expected loss over all tasks"; Reptile is robust to inner-loop length where shared-tail FOMAML degrades — [PDF](https://arxiv.org/pdf/1803.02999) §6
- Same paper, hyperparameters: Omniglot 5-way: inner Adam lr 0.001, 5 inner iterations (training), outer step 1.0 annealed to 0, 100k outer iterations, 50 eval inner iterations; Mini-ImageNet: 8 inner iterations, 50 eval inner iterations. CMA-ES search found "most hyper-parameters had little effect" — [PDF](https://arxiv.org/pdf/1803.02999) App. A
- Wu, Ren, Liao, Grosse, "Understanding Short-Horizon Bias in Stochastic Meta-Optimization", ICLR 2018, arXiv:1803.02021: short-horizon meta-objectives cause "serious bias towards small step sizes", picking learning rates too small "by multiple orders of magnitude, even with a moderately long 100-step horizon" — [arXiv](https://arxiv.org/abs/1803.02021)
- Flennerhag et al., "Transferring Knowledge across Learning Processes" (Leap), ICLR 2019, arXiv:1812.01054: argues transferring only final parameters struggles when tasks are loosely related; meta-learns an init minimising the expected length of the whole training path, and "outperforms similar meta and transfer learning methods when learning a task requires more than a handful of training steps" (Atari, millions of steps) — [arXiv](https://arxiv.org/abs/1812.01054v3)
- Collins, Mokhtari, Shakkottai, "How Does the Task Landscape Affect MAML Performance?", arXiv:2010.14672: in linear regression, MAML gains substantially over non-adaptive learning only if (i) tasks differ in hardness (GD convergence rate) and (ii) hard-task optima are closely packed and far from easy-task optima; stresses training MAML on hard tasks — [arXiv API record](https://arxiv.org/abs/2010.14672)
- Finn-lineage evidence on long inner loops (iMAML, Rajeswaran et al., arXiv:1909.04630, NeurIPS 2019) exists to make *long* inner loops tractable — itself an acknowledgement that MAML/Reptile are built around short adaptation (not re-fetched).

### Inferences
- If meta-training used k ≈ 5-10 small inner steps but test adaptation runs a few thousand steps (often with a different optimiser / lr), the test regime is outside the Taylor regime the init was optimised for. After thousands of steps on enough new-scene data, both inits converge toward the same basin (or one determined by the new data), so the difference vanishes. That matches standard fine-tuning practice where init mainly matters early and for generalisation from small data.
- With Reptile specifically, AvgGrad is weighted 2× relative to MAML's and AvgGradInner less, so a Reptile init is closer to the joint-training (pretrained) solution than a MAML init would be; with small α·k it is nearly the pretrained model. Equality with the pretrained model is the default expectation.
- Where to look for an advantage: evaluate at the meta-training adaptation budget (k steps, same α, same batch size), not at thousands of steps.

### Gaps
- No paper found that measures, for a learned dynamics/world model, the gap between Reptile-init and pretrained-init as a function of fine-tuning steps; this would need to be run in-house.

## Q3. When does meta-learning help, especially for robot dynamics; which robotics methods adapt only the last layer?

### Takeaway
Meta-learning helps when adaptation must happen with very few samples or steps (online, sub-second), when tasks cannot be averaged (ambiguous / conflicting dynamics), and under task diversity. The robotics successes (ALPaCA, Neural-Fly, adaptive-control-oriented meta-learning, safe-BO priors) mostly adapt a *linear last layer* in closed form or via an adaptive-control law, not full-network fine-tuning; GrBAL adapts with a gradient step on a short window of recent data.

### Cited Findings
- Nagabandi, Clavera, Liu, Fearing, Abbeel, Levine, Finn, "Learning to Adapt in Dynamic, Real-World Environments through Meta-Reinforcement Learning", ICLR 2019, arXiv:1803.11347: GrBAL (MAML-style) and ReBAL (recurrent) meta-train a dynamics model so that the past M timesteps adapt θ→θ′ to predict the next K steps; adaptation is "less than a second"; performance "largely unaffected" by K=M choice — [PDF](https://arxiv.org/pdf/1803.11347)
- Same paper: baselines include MB (no adaptation) and MB+DE (same MB model adapted at test time with a gradient step per timestep on the past M observations — i.e. naive online fine-tuning). On the real millirobot (~30 min random-policy data per terrain from 3 terrains), "both a model trained with a standard supervised learning objective (MB) and a GrBAL model achieve comparable performance" on training-distribution terrains; GrBAL "substantially outperforms MB and MB+DE" on novel conditions (missing leg, slopes, pose miscalibration, payload) — [PDF](https://arxiv.org/pdf/1803.11347) §6
- Nagabandi, Finn, Levine, "Deep Online Learning via Meta-Learning: Continual Adaptation for Model-Based RL", arXiv:1812.07671 (ICLR 2019): SGD-based online updates from a meta-learned prior plus EM with a Chinese-restaurant-process mixture of models for non-stationary tasks — [arXiv API record](https://arxiv.org/abs/1812.07671)
- Harrison, Sharma, Pavone, "Meta-Learning Priors for Efficient Online Bayesian Regression" (ALPaCA), WAFR 2018, arXiv:1807.08912: meta-learns a finite-dimensional feature encoding and a prior over the last-layer weights; online prediction is Bayesian linear regression in feature space (closed form, calibrated predictive density); compared to GPs and meta-learning baselines on regression, two simulated robots, and a lane-change task — [arXiv](https://arxiv.org/abs/1807.08912)
- Richards, Azizan, Slotine, Pavone, "Adaptive-Control-Oriented Meta-Learning for Nonlinear Systems", RSS 2021, arXiv:2103.04490: meta-learns nonlinear features for a linearly-parameterised adaptive controller; uses closed-loop tracking simulation as the base learner and tracking error as the meta-objective ("control-oriented"), and beats "regression-oriented" meta-learning on a planar rotorcraft in wind — [arXiv](https://arxiv.org/abs/2103.04490)
- O'Connell, Shi, et al., "Neural-Fly Enables Rapid Learning for Agile Flight in Strong Winds", Science Robotics 7(66), 2022, arXiv:2205.06908: DAIML learns a shared aerodynamic representation from "only 12 minutes of flight data"; online, only linear mixing coefficients are updated by a composite adaptation law; winds up to 43.6 km/h; "substantially smaller tracking error than state-of-the-art nonlinear and adaptive controllers" — [arXiv](https://arxiv.org/abs/2205.06908)
- Rothfuss et al., "Meta-Learning Priors for Safe Bayesian Optimization", CoRL 2022, arXiv:2210.00762: meta-learns GP priors (F-PACOH) from offline data for safe BO, with a framework to choose safety-compliant priors under data scarcity — [arXiv API record](https://arxiv.org/abs/2210.00762)
- Yin, Tucker, Zhou, Levine, Finn, "Meta-Learning without Memorization", ICLR 2020, arXiv:1912.03820: if meta-training tasks are not mutually exclusive, "the meta-learner can ignore the task training data and learn a single model that performs all of the meta-training tasks zero-shot, but does not adapt effectively" — [arXiv API record](https://arxiv.org/abs/1912.03820)
- Kumar, Fu, Pathak, Malik, "RMA: Rapid Motor Adaptation for Legged Robots", RSS 2021, arXiv:2107.04034: adapts in "fractions of a second" via an adaptation module that infers an extrinsics latent from recent history (no gradient-based fine-tuning), trained fully in sim, deployed on A1 without fine-tuning — [arXiv API record](https://arxiv.org/abs/2107.04034)
- Seo/Lee et al., "Context-aware Dynamics Model" (CaDM), ICML 2020, arXiv:2005.06800: learns a context latent from recent transitions (forward+backward prediction loss) and conditions the dynamics on it; better generalisation across dynamics on simulated robotics tasks — [arXiv API record](https://arxiv.org/abs/2005.06800)

### Inferences
- The robotics wins are in a regime of tens to hundreds of samples and sub-second adaptation (GrBAL window M; Neural-Fly / ALPaCA online last-layer updates). A test that gives both models thousands of fine-tuning steps on new-scene data is not that regime.
- GrBAL's own result says meta-training does not help in-distribution (MB ≈ GrBAL on training terrains). Its advantage was on OOD dynamics with few-step online adaptation, versus naive per-step fine-tuning (MB+DE).
- Memorisation risk: if a world model can infer the scene from the observation itself (e.g. the image shows the scene), tasks are not mutually exclusive and meta-learning collapses toward a multi-task model that ignores the support data — another reason it would equal plain pretraining.
- Recurrent / context-latent adaptation (ReBAL, RMA, CaDM) does in-context adaptation with no gradient steps. It is the natural fit when per-scene data arrives online and is small.

### Gaps
- Exact last-layer sizes, sample counts and quantitative errors for ALPaCA / Neural-Fly were not read in full (abstracts only).
- No head-to-head found (2023-2026) of Reptile/MAML vs pretraining + fine-tuning on a pixel/latent world model for manipulation.

## Q4. Efficient adaptation alternatives and their sample needs

### Takeaway
The most consistently supported alternatives are: (a) freeze features, refit a linear / Bayesian-linear head (ANIL / ALPaCA / Neural-Fly; linear probe), optionally followed by full fine-tuning (LP-FT); (b) in-context / context-latent adaptation (RMA, CaDM, ReBAL, transformer in-context dynamics); (c) test-time training with a self-supervised loss on unlabelled test data; (d) parameter-efficient adapters/LoRA. Full fine-tuning can distort good features and hurt out-of-distribution performance.

### Cited Findings
- Kumar, Raghunathan, Jones, Ma, Liang, "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution", ICLR 2022 (Oral), arXiv:2202.10054: across 10 distribution-shift datasets, full fine-tuning is ~2% better in-distribution but ~7% worse OOD than linear probing when features are good and shift is large; proposes LP-FT (linear probe then fine-tune) — [arXiv API record](https://arxiv.org/abs/2202.10054)
- Sun et al., "Test-Time Training with Self-Supervision for Generalization under Distribution Shifts", ICML 2020, arXiv:1909.13231: turns a single unlabelled test sample into a self-supervised problem and updates parameters before predicting; extends to online streams — [arXiv API record](https://arxiv.org/abs/1909.13231)
- Raghu et al. (ICLR 2020): head-only inner loop (ANIL) ≈ full-network MAML; NIL ≈ both — [PDF](https://arxiv.org/pdf/1909.09157)
- Miranda et al. 2023: the pretraining baseline that ties MAML is head-only fitting (L-BFGS on frozen features) — [arXiv HTML](https://arxiv.org/html/2306.13841v2)
- In-context robot models: RoboMorph (arXiv:2409.11815, preprint) trains a transformer "meta-dynamical model" of a Franka arm in context, no quantitative baselines on the abstract page — [arXiv](https://arxiv.org/abs/2409.11815); ICRT (ICRA 2025) adapts a policy from prompt trajectories without fine-tuning — [PDF](https://autolab.berkeley.edu/assets/publications/media/2025_ICRA_ICRT_camera_ready_v2.pdf) (search snippet only)
- Bornschein et al., "Fine-tuned In-Context Learners", arXiv:2512.19879 (LLM, Dec 2025): fine-tuning on k-shot in-context prompts combines ICL sample efficiency with fine-tuning gains; proposes prequential evaluation for hyperparameters without a separate validation set — [arXiv](https://arxiv.org/html/2512.19879) (search snippet only)
- LoRA (Hu et al., arXiv:2106.09685) and bottleneck adapters (Houlsby et al., arXiv:1902.00751) freeze the base and train small low-rank / bottleneck modules (not re-fetched) — [LoRA](https://arxiv.org/abs/2106.09685); [Adapters](https://arxiv.org/abs/1902.00751)

### Inferences
- Rough sample-regime ordering, from the cited setups: in-context / context latent (one window of recent transitions; zero gradient steps) < Bayesian last layer (tens-hundreds of samples, closed form, gives uncertainty) < LoRA/adapters (hundreds-thousands, a few hundred steps) < full fine-tuning (thousands of samples/steps, risk of feature distortion). Exact counts are task-dependent; no source gives a universal number.
- For a world model used inside a safety filter, a Bayesian last layer on frozen latent features (ALPaCA-style) gives calibrated predictive variance for free, which is useful for a margin/CBF.
- TTT is attractive when the new scene gives unlabelled observations only (e.g. reconstruct / predict-next-frame loss as the self-supervised task).

### Gaps
- No source quantified on-site sample counts for LoRA/adapters on dynamics models; claims above are inference.
- Did not find a 2024-2026 controlled study of in-context world-model adaptation vs fine-tuning for manipulation.

## Q5. Evaluation pitfalls

### Takeaway
Compare adaptation as a curve (error vs number of fine-tuning steps and vs number of new-scene samples) with multiple seeds and confidence intervals on a large held-out set; match compute, optimiser and lr; small-batch single-point validation and overlapping intervals have led to wrong "meta-learning helps / does not help" conclusions in the literature.

### Cited Findings
- Miranda et al.: tiny effect sizes, decisions made with Cohen's d and 95% CIs; they argue overlapping intervals in prior work produced overly broad equivalence claims; t-tests on large batches give p≈0 and are misleading; iteration counts between methods were not matched — [arXiv HTML](https://arxiv.org/html/2306.13841v2)
- Chen et al. 2019: method differences shrink with deeper backbones, so comparisons at one backbone size can mislead — [arXiv](https://arxiv.org/abs/1904.04232)
- Dhillon et al. 2020: results used "to highlight limitations of current benchmarks and few-shot protocols" — [arXiv](https://arxiv.org/abs/1909.02729)
- Agarwal et al., "Deep RL at the Edge of the Statistical Precipice", NeurIPS 2021 Outstanding Paper, arXiv:2108.13264: point estimates from few runs ignore statistical uncertainty; recommends interval estimates (rliable) — [arXiv API record](https://arxiv.org/abs/2108.13264)
- Reptile paper reports 3 seeds with CIs; eval uses 50 inner iterations vs 5-8 training iterations — [PDF](https://arxiv.org/pdf/1803.02999) App. A
- Wu et al. 2018: horizon of the evaluation/meta-objective changes which lr/init looks best — [arXiv](https://arxiv.org/abs/1803.02021)

### Inferences
- Practical protocol for the Reptile-vs-pretrained world-model test:
  1. Report validation error at steps {0, 1, 5, 10, 50, 100, 500, 1000, 3000} and at new-scene data sizes {1, 5, 20, 100, all episodes}; the init only matters at the left end.
  2. Use the *same* optimiser, lr and batch size as the Reptile inner loop for the early points; then also the fine-tuning recipe used in practice.
  3. Validate on a fixed, large held-out set of new-scene rollouts (not a single batch); ≥3 seeds; report CIs or bootstrap intervals.
  4. Match total pretraining compute / data seen (Reptile vs multi-task pretraining).
  5. Add a head-only (linear / Bayesian last layer) and a frozen-feature probe arm for both inits, to test the feature-reuse hypothesis directly; optionally CKA of features before/after fine-tuning.
  6. Check memorisation: does the zero-step model already identify the scene from its input? If so, the meta-learner had no reason to learn to adapt.
  7. Score on the downstream metric (filter margin / outcome prediction), not just one-step MSE, echoing the control-oriented argument of Richards et al.

### Gaps
- No world-model-specific evaluation standard for "adaptation curves" was found; protocol above is synthesised from few-shot and RL evaluation literature.
