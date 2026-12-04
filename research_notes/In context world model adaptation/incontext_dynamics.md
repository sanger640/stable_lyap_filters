# In-context and context-conditioned learned dynamics / world models for robotics and physics

Verification legend (applies to every bullet):
- **[V]** = abstract or page fetched/searched in this session (2026-12-02) and the claim checked against it.
- **[K]** = paper and arXiv ID known with high confidence from prior knowledge but NOT re-fetched this session (tool budget). The report writer should treat [K] details (numbers, exact loss names) as needing a spot-check before quoting them in a paper.
- 2026 preprints (arXiv 26xx.xxxxx) were all [V] at abstract level only; none has peer review listed unless stated.

## Q1. Context-conditioned dynamics (CaDM, learning-to-adapt, RMA, PEARL, VariBAD, Dreamer-with-context, online sysID)

### Takeaway
The dominant recipe is "encode a short window of recent transitions into a latent context vector, condition the dynamics on it" (CaDM, ReBAL, PEARL, VariBAD, RMA/UP-OSI), trained across many randomized dynamics; what varies is (a) whether a privileged ground-truth parameter supervises the encoder (RMA, UP-OSI) or it is learned end-to-end from prediction loss (CaDM, PEARL), and (b) the auxiliary loss used to keep the context informative (CaDM's backward-dynamics loss, temporal consistency). Explicit context conditioning in Dreamer-style RSSMs beats "just append context to the observation" and "hidden context".

### Cited Findings
- **CaDM** (Lee, Seo, Lee, Lee, Shin; ICML 2020; arXiv 2005.06800): splits global dynamics learning into (1) learning a context latent vector capturing local dynamics and (2) predicting next state conditioned on it; a novel loss makes the context useful for predicting both **forward and backward** dynamics; claims superior generalization over existing RL schemes on simulated robotics/control. [V] — [arXiv](https://arxiv.org/abs/2005.06800). (Encoder reads the K most recent transitions — [K], not on the abstract page.)
- **"Learning to Adapt in Dynamic, Real-World Environments Through Meta-RL"** (Nagabandi, Clavera, Liu, Fearing, Abbeel, Levine, Finn; ICLR 2019; arXiv 1803.11347): model-based meta-RL with a gradient-based variant (GrBAL, MAML on the dynamics model using the last M steps) and a recurrent variant (ReBAL), adapting online from recent experience on a real legged millirobot. [K] — [arXiv](https://arxiv.org/abs/1803.11347).
- **MOLe** "Deep Online Learning via Meta-Learning: Continual Adaptation for Model-Based RL" (Nagabandi, Finn, Levine; ICLR 2019; arXiv 1812.07671): mixture of dynamics models with a Chinese-restaurant-process prior to handle non-stationary, recurring tasks. [K] — [arXiv](https://arxiv.org/abs/1812.07671).
- Note on "TESP": the acronym belongs to a different paper, "Meta Reinforcement Learning with Task Embedding and Shared Policy" (Lan et al., IJCAI 2019, arXiv 1905.06527), a task-embedding meta-RL policy method, not the Nagabandi dynamics paper. [K] — [arXiv](https://arxiv.org/abs/1905.06527).
- **RMA** (Kumar, Fu, Pathak, Malik; RSS 2021; arXiv 2107.04034): phase 1 trains a policy with an encoder of privileged environment factors (mass, friction, motor strength, terrain) into an "extrinsics" vector; phase 2 trains an adaptation module to regress that extrinsics vector from recent state-action history; deploys on A1 quadruped with no real-world fine-tuning. [K] — [arXiv](https://arxiv.org/abs/2107.04034).
- **UP-OSI** (Yu, Tan, Liu, Turk; RSS 2017; arXiv 1702.02453): Universal Policy conditioned on dynamics parameters + Online System Identification network predicting those parameters from history — the precursor of RMA's privileged-then-history structure. [K] — [arXiv](https://arxiv.org/abs/1702.02453).
- **PEARL** (Rakelly, Zhou, Quillen, Finn, Levine; ICML 2019; arXiv 1903.08254): probabilistic context variable z inferred by a permutation-invariant encoder (product of Gaussian factors over individual transitions), posterior sampling for exploration. [K] — [arXiv](https://arxiv.org/abs/1903.08254).
- **VariBAD** (Zintgraf et al.; ICLR 2020; arXiv 1910.08348): recurrent encoder produces a posterior over task latent; decoder reconstructs past AND future transitions/rewards (a learned world model) — the policy conditions on the belief, approximating Bayes-adaptive behaviour. [K] — [arXiv](https://arxiv.org/abs/1910.08348).
- **cRSSM / "Dreaming of Many Worlds"** (Prasanna, Farid, Rajan, Biedenkapp; RLJ/RLC 2024; arXiv 2403.10967): contextual RSSM modifying DreamerV3's world model to take context variables (e.g., mass) explicitly; compared on two CARL tasks against naive context integration (context appended as observation) and "Hidden Context" (trained on many contexts without access to them); systematic context conditioning improved zero-shot generalization of policies trained in the model's dreams. Context is observed (given), not inferred. [V] — [arXiv](https://arxiv.org/abs/2403.10967); [RLJ](https://rlj.cs.umass.edu/2024/papers/Paper167.html).
- **Temporal consistency for contextual offline meta-RL** (Nakhaei, Scannell, Luck, Pajarinen; arXiv 2603.02935; NeurIPS 2026 per comments): infers task representation from transition histories; enforcing **multi-step latent predictions** (temporal consistency) prevents representation collapse; argues contrastive learning fails to identify task-specific dynamics and reconstruction can be insufficient for long-horizon dependencies; evaluated on MuJoCo, Contextual DMC, MetaWorld (zero- and few-shot). No numbers on the abstract page. [V] — [arXiv](https://arxiv.org/abs/2603.02935).
- **PhysiCalWorld: In-Context Physics Calibration for World Models** (Luo, He, Dai, Nam, Fu, Chai, Fazeli, Park; arXiv 2610.30125, Oct 2026, preprint): encodes one exploratory interaction clip from the test scene into a compact "physics descriptor token" used as an in-context prompt for an action-conditioned latent world model (DINO-WM-style); no fine-tuning, no physics labels (trained on latent prediction loss only); targets mass distribution, joint damping, surface friction; claims gains in rollout accuracy and visual planning success and that descriptors form a physically structured latent space that extrapolates beyond training ranges. Search snippet indicates a 12-frame context. No context-ablation reported on the abstract page. [V] — [arXiv](https://arxiv.org/abs/2610.30125).
- **CAPTURE / "Dynamics as Prompts: In-Context Learning for Sim-to-Real System Identifications"** (arXiv 2410.20357): causal transformer reads interaction histories as context and adjusts simulator parameters online to align sim and real trajectories; object scooping and air hockey; ≥70% sim-to-real success on scooping across three objects. Note: this updates *simulator* parameters, not a learned world model. [V, search snippet] — [arXiv](https://arxiv.org/abs/2410.20357).
- **LocoFormer** (arXiv 2509.23745, CoRL 2025): long-context transformer policy with multi-episode in-context adaptation, trained with large-scale RL on procedurally generated robots. Policy, not dynamics model. [V, search snippet] — [arXiv](https://arxiv.org/abs/2509.23745).
- **Neural-Fly** (O'Connell et al.; Science Robotics 2022; arXiv 2205.06908): meta-learned (domain-adversarially regularised) basis functions for residual aerodynamics, with online adaptation of only the linear coefficients by adaptive control — "learn the features offline, adapt a few linear weights online". [K] — [arXiv](https://arxiv.org/abs/2205.06908).
- Hidden-parameter MDPs (Doshi-Velez & Konidaris 2016, arXiv 1308.3513; Killian et al. NeurIPS 2017, arXiv 1706.06544) formalise "family of dynamics indexed by a latent parameter" that all of the above assume. [K] — [arXiv](https://arxiv.org/abs/1706.06544).
- **Survey**: Beck et al. "A Survey of Meta-Reinforcement Learning" (arXiv 2301.08028) organises black-box (recurrent/transformer), task-inference (PEARL/VariBAD) and PPG (MAML-style) methods. [K] — [arXiv](https://arxiv.org/abs/2301.08028).

### Inferences
- For a manipulation world model, two structurally different options exist: (i) RMA-style two-stage (privileged property vector in sim -> regress it from history), which guarantees the latent means something physical but caps it to the properties you randomised; (ii) end-to-end (CaDM/PEARL/PhysiCalWorld), which can capture unnamed factors but has no guarantee the latent is used (see Q5).
- Context *given* (cRSSM) vs context *inferred* (PhysiCalWorld, CaDM) is a sharp split; "simulator parity with properties given" is the cRSSM regime and is strictly easier than inference.
- PhysiCalWorld is the closest 2026 match to "in-context calibration of a latent manipulation world model", but its abstract gives no shuffled-context / zero-context control, so it does not yet establish context *use*.

### Gaps
- Exact CaDM encoder details and numbers were not re-read this session (abstract only).
- No PhysiCalWorld numbers or environment names were available from the abstract page.
- Did not find a Dreamer-style world model that *infers* context from history and reports a context-shuffle ablation on contact-rich manipulation.

## Q2. Neural processes / attentive neural processes as in-context dynamics (pooling vs cross-attention)

### Takeaway
Neural processes are the canonical "set encoder -> condition the predictor" in-context learner; the ANP paper's central finding is that the vanilla NP **underfits the context** (inaccurate predictions even at observed points) and that letting each query attend to individual context points fixes it — directly relevant to dynamics models that mean-pool a context window into one vector.

### Cited Findings
- **ANP** (Kim, Mnih, Schwarz, Garnelo, Eslami, Rosenbaum, Vinyals, Teh; arXiv 1901.05761; ICLR 2019 [K]): "NPs suffer a fundamental drawback of underfitting, giving inaccurate predictions at the inputs of the observed data they condition on"; fix = incorporate attention so each input location attends to relevant context points; "greatly improves the accuracy of predictions". [V] — [arXiv](https://arxiv.org/abs/1901.05761). The attribution of underfitting to the **mean-aggregation bottleneck** is made in the paper body (not the abstract) — [K].
- **CNP** (Garnelo et al., ICML 2018, arXiv 1807.01613) and **NP** (Garnelo et al., 2018, arXiv 1807.01622): encode each (x,y) context pair, aggregate by mean, decode targets; permutation invariant, O(n+m). [K] — [CNP](https://arxiv.org/abs/1807.01613), [NP](https://arxiv.org/abs/1807.01622).
- PEARL's context encoder is the same structural choice (permutation-invariant product of per-transition Gaussian factors), i.e. a pooled bottleneck. [K] — [arXiv](https://arxiv.org/abs/1903.08254).
- PhysiCalWorld compresses the context clip into **one descriptor token** (a pooled bottleneck by design) — [V] — [arXiv](https://arxiv.org/abs/2610.30125).

### Inferences
- A single context vector is a deliberate information bottleneck: good for a physically interpretable, low-dimensional property estimate (mass, friction), bad when the relevant information is a specific past event (e.g., "this exact contact configuration toppled last time"). For rare, event-specific information, cross-attention to individual context transitions (ANP/transformer style) or retrieval (Q4) is the better structural fit.
- A cheap diagnostic borrowed from the ANP paper: evaluate the dynamics model's error *on the context transitions themselves*. If it cannot reproduce transitions it was just shown, the context path is underfitting/bottlenecked.

### Gaps
- Found no paper directly comparing mean-pooled vs cross-attention context for robot rigid-body dynamics with a quantitative result; the ANP evidence is on 1D regression / image completion.

## Q3. Transformers as in-context system identifiers / physics learners; GNS with inferred parameters

### Takeaway
There is a mature line showing transformers trained on a distribution of systems perform system identification in context (Forgione et al. for control; Garg et al. and Bai et al. for function classes), plus 2024-2026 "physics foundation model" work (Zebra, GPhyT, VICON, ICON) that infers PDE parameters from context frames. For rigid/deformable manipulation, graph-network dynamics conditioned on an inferred property (AdaptiGraph) is the closest analogue, but property inference there is done by optimisation, not a forward pass.

### Cited Findings
- **Forgione, Pura, Piga, "From System Models to Class Models: An In-Context Learning Paradigm"** (IEEE Control Systems Letters 2023; arXiv 2308.13380): meta-model trained on a potentially infinite stream of synthetic data from systems randomly drawn from a class; given a short I/O context from a new system it implicitly discerns its dynamics; transformers for one-step and multi-step simulation; code `forgi86/sysid-transformers`. [V] — [arXiv](https://arxiv.org/abs/2308.13380); [code](https://github.com/forgi86/sysid-transformers).
- Follow-ups: in-context sysID with meta-model adaptation (arXiv 2312.04083) [V, title-level]; "Enhanced Transformer architecture for in-context learning of dynamical systems" (arXiv 2410.03291), addresses quadratic attention cost [V] — [arXiv](https://arxiv.org/abs/2410.03291); "Learning Nonlinear Systems In-Context: From Synthetic Data to Real-World Motor Control" (arXiv 2602.07173, Feb 2026): synthetic pretraining enables in-context adaptation to real motors with unmodeled loads [V, snippet] — [arXiv](https://arxiv.org/abs/2602.07173).
- **Garg, Tsipras, Liang, Valiant, "What Can Transformers Learn In-Context? A Case Study of Simple Function Classes"** (NeurIPS 2022; arXiv 2208.01066): transformers trained from scratch in-context-learn linear functions at least as well as least squares, and also sparse linear functions, 2-layer MLPs, decision trees. [K] — [arXiv](https://arxiv.org/abs/2208.01066).
- **Bai, Chen, Wang, Xiong, Mei, "Transformers as Statisticians"** (NeurIPS 2023; arXiv 2306.04637): constructive proofs that transformers implement ridge/Lasso/GLM fitting and gradient descent in context, and can do **in-context algorithm selection** (choose a different estimator depending on the input sequence). [K] — [arXiv](https://arxiv.org/abs/2306.04637).
- **Zebra** (Serrano et al.; ICML 2025; arXiv 2410.03437): generative autoregressive transformer pretrained on PDE trajectories with varying coefficients; handles variable context sizes; generalises to unseen PDE parameters **without gradient updates**. [V] — [arXiv](https://arxiv.org/abs/2410.03437).
- **GPhyT, "Towards a Physics Foundation Model"** (arXiv 2509.13805): transformer trained on 1.8 TB of simulation data; reports in-context learning on unseen physical systems and stable 50-step rollouts. [V, snippet] — [arXiv](https://arxiv.org/abs/2509.13805).
- **VICON** (arXiv 2411.16063): vision-transformer in-context operator network for 2D time-dependent PDEs from limited frames, variable strides. [V, snippet] — [arXiv](https://arxiv.org/abs/2411.16063).
- **ICON, In-context operator learning** (Yang, Liu, Osher; PNAS 2023; arXiv 2304.07993): one network learns many operators from prompt examples of (condition, QoI) pairs. [K] — [arXiv](https://arxiv.org/abs/2304.07993).
- **AdaptiGraph** (Zhang, Li, Hauser, Li; arXiv 2407.07889; RSS 2024 workshop best paper per project page): graph neural dynamics with particle-level material type + continuous property variable (stiffness for rope/cloth, granularity, centre of pressure for rigid boxes); **estimates unseen objects' property by inverse optimisation through a few interactions** at deployment; four material types, one property each. [V] — [arXiv](https://arxiv.org/abs/2407.07889); [project](https://robopil.github.io/adaptigraph).
- Learned rigid-body simulators: Allen et al., "Graph network simulators can learn discontinuous, rigid contact dynamics" (CoRL 2022, arXiv 2210.xxxx — exact ID not verified) and FIGNet (arXiv 2212.03574) — [K], no parameter inference.

### Inferences
- The Forgione/Garg/Bai results all rely on (a) a known, well-specified *class* of systems for synthetic pretraining and (b) very large numbers of distinct sampled systems; that maps onto "perturbed sim copies" only if the copies are numerous and the hidden parameters actually change outcomes.
- AdaptiGraph is optimisation-based (gradient steps on the property at test time), so it is "few-shot" but not "in-context"; a forward-pass encoder replacing the inverse optimisation is an obvious, unpublished-as-far-as-found variant.

### Gaps
- I did not find a verified paper titled "Learning physical simulation in context"; closest verified are Zebra, GPhyT, VICON, PhysiCalWorld.
- No verified in-context *rigid-body contact* parameter inference paper (friction/mass from a few frames) with a forward pass on manipulation scenes, other than PhysiCalWorld.

## Q4. Retrieval-augmented dynamics / world models; adaptive object-centric world models

### Takeaway
Retrieval is well established for policies/agents (retrieval-augmented RL, REGENT, Ctrl-World history frames) but **retrieval-augmented learned dynamics for physical rigid-body prediction is thin**; the robotics instances found are 2025-2026 preprints and mostly about video world models or policies.

### Cited Findings
- **Retrieval-Augmented RL** (Goyal et al.; ICML 2022; arXiv 2202.08417): agent attends over retrieved trajectories from a dataset via a retrieval process trained end to end. [K] — [arXiv](https://arxiv.org/abs/2202.08417).
- **Large-scale retrieval for RL** (Humphreys et al.; NeurIPS 2022; arXiv 2206.05314): Go agent retrieves nearest-neighbour board states from tens of millions of positions. [K] — [arXiv](https://arxiv.org/abs/2206.05314).
- **REGENT** (Sridhar et al.; ICLR 2025; arXiv 2412.04759): retrieval-augmented generalist agent; a 1-nearest-neighbour baseline is already strong and the transformer interpolates between retrieved context and its own prediction. [K] — [arXiv](https://arxiv.org/abs/2412.04759).
- **Ctrl-World** (arXiv 2510.10125): controllable multi-view generative world model for manipulation; sparse history frames are added to the context with pose information so the model can attend to similar past states. [V, snippet] — [arXiv](https://arxiv.org/abs/2510.10125).
- **"Retrieve, Don't Retrain"** (arXiv 2606.15631, Jun 2026): retrieval into a policy on top of a video world-action model (Cosmos Policy); retrieved trajectories supply coarse motion. [V, snippet] — [arXiv](https://arxiv.org/abs/2606.15631).
- Non-robotics retrieval world models: R-WoM (arXiv 2510.11892, LLM computer-use agents) and RAWM (EMNLP 2025 Findings). [V, snippet] — [arXiv](https://arxiv.org/abs/2510.11892).
- Object-centric adaptive: AdaptiGraph (see Q3); PhysiCalWorld (see Q1). [V]

### Inferences
- A retrieval-augmented manipulation world model (key = current object-relational state + planned action, value = observed outcome from play / earlier copies) appears to be an open niche; REGENT's finding that 1-NN is already a strong baseline suggests a nearest-neighbour outcome lookup is the right first control before any learned retrieval.

### Gaps
- No verified paper on retrieval-augmented *physical* dynamics for contact-rich rigid-body manipulation with quantitative results. "Nearest-neighbour dynamics" as a named robotics baseline was not found in this session.

## Q5. What makes context get used vs ignored (task ambiguity, shortcuts, data distribution, transience, task diversity, auxiliary losses)

### Takeaway
Context is used only when (1) the hidden variable genuinely changes the targets across training tasks so that a context-free model pays a loss, (2) task diversity is above a threshold (otherwise the model memorises the training tasks: in-weights learning), (3) the data is "bursty" (context items recur within a sequence) with many rare items, and (4) training does not run long enough for in-weights learning to displace ICL (transience). Architecturally, encoder collapse and behaviour-policy shortcuts are documented failure modes; auxiliary predictive losses (backward dynamics, multi-step temporal consistency) and privileged supervision are the main counter-measures.

### Cited Findings
- **Chan et al., "Data Distributional Properties Drive Emergent In-Context Learning in Transformers"** (NeurIPS 2022 Oral; arXiv 2205.05055): ICL emerges when data are **bursty** (items cluster in time) and contain **many rarely occurring classes**; stronger when item meanings are dynamic; ICL initially traded off against in-weights learning, but a **Zipfian** distribution let both coexist; naturalistic data elicited ICL in transformers but not recurrent models. [V] — [arXiv](https://arxiv.org/abs/2205.05055).
- **Singh et al., "The Transient Nature of Emergent In-Context Learning in Transformers"** (arXiv 2311.08360; NeurIPS 2023 [K]): ICL emerges then disappears in favour of in-weights learning while training loss keeps decreasing; occurs across model sizes and datasets; L2 regularisation may make ICL persistent; initial evidence the cause is ICL-vs-IWL circuit competition. [V] — [arXiv](https://arxiv.org/abs/2311.08360).
- **Raventós, Paul, Chen, Ganguli, "Pretraining Task Diversity and the Emergence of Non-Bayesian In-Context Learning for Regression"** (arXiv 2306.15063; NeurIPS 2023 [K]): a **task-diversity threshold** for ICL on linear regression; below it the transformer behaves like the Bayes estimator with the *pretraining task distribution as prior* and fails on unseen tasks; above it, it behaves like ridge regression and solves unseen tasks. [V] — [arXiv](https://arxiv.org/abs/2306.15063).
- **Kirsch, Harrison, Sohl-Dickstein, Metz, "General-Purpose In-Context Learning by Meta-Learning Transformers"** (arXiv 2212.04458): phase transitions between memorisation, task identification, and general-purpose learning induced by model size, **number of tasks**, and meta-optimisation; capability bottlenecked by accessible **state size (memory)** rather than parameter count; biasing the training distribution helps meta-generalisation; also documents loss plateaus in meta-training. [V] — [arXiv](https://arxiv.org/abs/2212.04458).
- Nguyen & Reddy (arXiv 2412.00104): memorisation-to-generalisation transition is **sharp in task diversity**, attributed to differential learning kinetics of sub-circuits rather than capacity. [V, snippet] — [arXiv](https://arxiv.org/abs/2412.00104).
- **CCM** (Fu et al.; AAAI 2021; arXiv 2009.13891): context encoders trained by dynamics/reconstruction prediction "over-fit on the commonly-shared dynamics transitions and model irrelevant dependencies"; proposes contrastive context learning. [V, snippet] — [arXiv](https://arxiv.org/abs/2009.13891).
- **Entropy-regularised task representation for offline meta-RL** (arXiv 2412.14834): the behaviour policy shifts the context distribution so the encoder embeds behaviour-policy characteristics rather than the task (a shortcut). [V, snippet] — [arXiv](https://arxiv.org/abs/2412.14834).
- **Temporal consistency** (arXiv 2603.02935): multi-step latent prediction prevents encoder representation collapse (constant-vector solution); contrastive alone fails to identify task-specific dynamics. [V] — [arXiv](https://arxiv.org/abs/2603.02935). (Note: this contradicts CCM's preference for contrastive over prediction-based context learning; the two papers disagree on which auxiliary objective is better.)
- **CaDM**: backward-dynamics loss added specifically to make the context vector informative. [V] — [arXiv](https://arxiv.org/abs/2005.06800).
- **cRSSM**: "Hidden Context" (train on many contexts without access) underperforms explicit context conditioning. [V] — [arXiv](https://arxiv.org/abs/2403.10967).
- **ICRL survey** (Moeini, Wang, Beck, Blaser, Whiteson, Chandra, Zhang; arXiv 2502.07978): organises in-context RL by pretraining (supervised e.g. Algorithm Distillation / DPT vs RL pretraining), theory, and architecture. [V] — [arXiv](https://arxiv.org/abs/2502.07978). Algorithm Distillation (Laskin et al., ICLR 2023, arXiv 2210.14215) and DPT (Lee et al., NeurIPS 2023, arXiv 2306.14892) [K].

### Inferences
- Applied to a world model trained on "play + perturbed sim copies": if the perturbations (mass, friction, geometry) rarely change the *outcome class* of a transition, a context-free model already achieves low loss and has no incentive to read the context — the "base model already does well" shortcut. The context will be learned only on transitions where copies disagree. Practical consequence: measure the loss gap between context-free and context-conditioned models specifically on transitions where copies disagree, and up-weight or oversample those (a "bursty" construction: several transitions from the *same* copy in one sequence, as Chan et al. found necessary).
- Raventós et al. predicts a concrete failure mode: with too few distinct perturbed copies, the model will memorise the training copies' prior and look in-context only within that set; the number of distinct copies (task diversity) is the knob to sweep.
- Singh et al. implies early stopping / L2 checkpoint selection on an ICL-specific validation metric (e.g., gain from correct-vs-shuffled context), not on overall loss.
- Standard controls to show context use: shuffled context (context from a different copy), zero/empty context, and the ANP-style "reproduce the context transitions" check.

### Gaps
- No paper found that reports ICL transience or the diversity threshold specifically for learned *physical dynamics* models (all evidence is from classification / regression / meta-RL).
- No verified "context dropout" paper for dynamics models was found this session; curriculum/context dropout remains unverified as a technique for this setting.

## Q6. Rare events: weighting / retrieving contact-rich transitions; world models for rare contact outcomes or safety

### Takeaway
2026 saw a cluster of preprints arguing that action-conditioned world models are unreliable exactly on rare, interaction-critical transitions (failed contact, slips) and fixing it with failure data, loss reweighting toward contact/action-affected regions, or adversarially mined trajectories. None of these is an in-context method; they change data and loss weighting.

### Cited Findings
- **WorldReforge / "Beyond the Happy Path: Generalizing Robot World Models from Simulated Failures"** (Zhao, ..., Shen; arXiv 2611.33925, Nov 2026): across five pretrained action-conditioned world models, object-motion error is at most **10.4% lower than a static copy-first-frame baseline**, and two models do worse than it; builds ~62k simulated failure trajectories by perturbing reference grasps (position, orientation, closure timing) with ground-truth pose/contact; an Interaction-Alignment loss concentrates reconstruction on object/contact regions; on Cosmos3 Nano object trajectory error drops 28.2% (35.0% on unseen objects), and error in predicting **how two actions' outcomes diverge drops 43.3%**; sim-only training improves reconstruction on DROID and real failure videos; failed contact teaches object response, successful holding teaches persistence. [V] — [arXiv](https://arxiv.org/abs/2611.33925).
- **CAER: Causal Action Effect Reweighting** (Fang et al.; arXiv 2608.30897, Aug 2026): uniform per-token MSE lets static background dominate so action effects are underfit; CAER compares predictions with vs without action conditioning to find action-affected tokens and reweights the loss there (total weight conserved), online, no annotations; claims better physical consistency/controllability. No numbers on the abstract page. [V] — [arXiv](https://arxiv.org/abs/2608.30897).
- **PROWL** (UCL / Odyssey; arXiv 2605.18803, May 2026): KL-constrained adversarial policy seeks high-error trajectories of a diffusion world model; prioritized buffer ranks by prediction error, action fidelity, learning progress; fine-tune on them; MineRL, 3-11% mean gains on 27 novel action-composition modes; too-weak KL leads to reward hacking (camera thrashing). [V, snippet] — [arXiv](https://arxiv.org/abs/2605.18803).
- **PlayWorld** (arXiv 2603.09030): training video world models on autonomous robot **play** instead of success-biased demos yields more diverse contact events and failure modes; up to 40% improvement in failure prediction / policy evaluation over human-collected data. [V, snippet] — [arXiv](https://arxiv.org/abs/2603.09030).
- **STRESSDREAM** (arXiv 2606.00267): steers world-model imagination toward plausible failure events for robust policy evaluation. [V, snippet] — [arXiv](https://arxiv.org/abs/2606.00267).
- Conformal failure prediction with a VAE latent world model (arXiv 2603.06987). [V, snippet] — [arXiv](https://arxiv.org/abs/2603.06987).
- **Curious Replay** (Kauvar et al.; ICML 2023; arXiv 2306.15934): prioritises replay of transitions with high world-model loss (plus count bonus) in DreamerV3, improving adaptation to environment changes. [K] — [arXiv](https://arxiv.org/abs/2306.15934).
- Safety in latent world models: latent-space reachability for safety filtering (Nakamura et al., arXiv 2502.00935) [K] — [arXiv](https://arxiv.org/abs/2502.00935); "Safe in-context reinforcement learning" (Moeini et al., arXiv 2509.25582) cited in a 2026 non-stationarity ICRL survey (arXiv 2607.11906) [V, reference-list only] — [arXiv](https://arxiv.org/abs/2509.25582).

### Inferences
- WorldReforge's "≤10.4% better than static" and "action-divergence error" metric directly measure the property a fork-based safety filter needs (does the model separate two actions' outcomes?). Its 43.3% reduction came from failure data + contact-focused loss, not from in-context conditioning, suggesting data/loss fixes should precede adding a context path.
- CAER's with/without-action comparison is structurally the same as a "with/without context" comparison; the same trick could weight transitions where context changes the prediction, making the model pay attention to context exactly on rare, property-sensitive contacts (interpretation, not published).
- PlayWorld supports using play data (rather than demonstrations) as the base distribution for contact-rich world models.

### Gaps
- No paper found that combines in-context/context-conditioned dynamics with explicit rare-event weighting or retrieval of contact-rich transitions.
- All 2026 rare-event papers are unrefereed preprints with author-only evaluations; quantitative claims were read from abstracts only (CAER and STRESSDREAM give no numbers there).
