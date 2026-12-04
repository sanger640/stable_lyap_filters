# Machenta Labs and the Johns lab (Imperial Robot Learning Lab): in-context / meta-learned manipulation, and what transfers to a context-conditioned world model

Researched 2026-12-02. Note on the name: the company calls itself "Machenta" (machenta.com). I found no source using "Machenta Labs".

## 1. Machenta: company, founders, funding, product, public claims

### Takeaway
Machenta is a London spinout from Edward Johns' Imperial lab. Johns is CEO and Vitalis Vosylius (the first author of Instant Policy) is CTO. On 27 Oct 2026 it announced a $40M (reported as £30M) seed co-led by Creandum and Union Square Ventures. Its product is a "Vision-Demo-Action" (VDA) model: one real demonstration goes in and closed-loop actions come out, with no weight updates, and pretraining is entirely in simulation. Every capability figure is company-reported. I found no independent evaluation.

### Cited Findings
**Verified facts (company and press agree)**
- Founders: Professor Edward Johns (co-founder, CEO) and his former PhD student Vitalis Vosylius (co-founder, CTO). Johns brought his Imperial PhD team. The work began about six years earlier at Imperial. — [BusinessCloud](https://businesscloud.co.uk/news/machenta-building-frontier-ai-for-robots-raises-30m/); [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/)
- Funding: a seed round co-led by Creandum and Union Square Ventures. It is reported as $40M ([VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/), citing Business Insider and the Machenta blog) and as £30M ([BusinessCloud](https://businesscloud.co.uk/news/machenta-building-frontier-ai-for-robots-raises-30m/)). These are the same round in two currencies. Imperial's own headline reads "Imperial AI spinout Machenta raises $40 million to make robots instant learners" — [Imperial News](https://www.imperial.ac.uk/news/articles/2026/imperial-ai-spinout-machenta-raises-40-million-to-make-robots-instant-learners/) (headline only; the page returned 403 to my fetch).
- Valuation not disclosed. 11 employees. Focused on research, with "no near-term plans to commercialize". Robot builders can register interest, but early model access is not open. — [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/); [Humanoids Daily](https://www.humanoidsdaily.com/news/machenta-40-million-instant-robot-learning)
- Early backer Hoxton Ventures. UK filings suggest an earlier round of about £4.3M in 2025. The company was founded in 2025. — [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/) (I did not check Companies House myself)
- Use of funds: hiring, compute, more simulated training data for harder and more precise tasks, and a new office and lab in King's Cross. — [BusinessCloud](https://businesscloud.co.uk/news/machenta-building-frontier-ai-for-robots-raises-30m/); [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/)

**Product claims (company blog "Introducing Instant Robot Learning", 27 Oct 2026)** — [Machenta blog](https://machenta.com/blog/instant-robot-learning)
- Model: the "Vision-Demo-Action model (VDA)". Its inputs are camera images plus a demonstration (no language). It predicts actions end-to-end in closed loop.
- Training: a "meta-learning objective", so the model "learns how to learn" rather than memorising tasks. The simulated data randomises objects, tasks, configurations, environments, demonstrations and embodiments.
- Verbatim: "the first robot foundation model which has learned how to learn new tasks instantly"; "trained entirely in simulation without a single pixel of real-world training data"; "physical vibe coding"; "Compute scales the model."
- Lineage named on the page: Implicit Graph Alignment (CoRL 2023), Instant Policy (ICLR 2025), and Learning a Thousand Tasks in a Day (as the language/retrieval extension). The page gives no architecture details (no graphs, point clouds or diffusion stated).
- One model runs on six robots with different camera setups and four teaching modes: leader-follower, VR controller, kinaesthetic, and bare hands. It claims a "one-shot, one-person factory": three robots with different grippers, cameras and teaching modes automate an assembly line "within just two minutes".
- Tasks shown: toolbox tidying, stacking cans in a rack, tending a bag-sealer machine, cable sorting, mannequin dressing, packaging.
- Reliability (hour-long self-resetting runs): block placement 74/74, screwdriver handover 78/78, bottle uprighting 97/99. The two failures were a potential collision and kinematic limits. The authors call these tasks "relatively simple".
- Behaviours claimed without being in the demo: disturbance recovery, re-adapting when objects are swapped, steerability (the same scene behaves differently depending on the demo), multi-demo object generalisation, and demo stitching for long tasks.
- Not reported: compute, dataset size, success rates on unseen tasks. Scaling is framed as a hypothesis whose results will come "later".

**Press language vs substance**
- Johns told Business Insider the model was trained "without a single pixel of real-world data". A video shared with BI shows three robots packing and closing a box on an assembly line. — [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/) (I did not access the BI original)
- Admitted limits: precise, complex movements remain hard ("It isn't perfect yet"). Earlier lab versions needed about 30 minutes of extra data collection per task, a step Machenta wants to remove. — [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/)
- Analyst caveats: "instant" refers to adapting to a new task, not to total training. "No real-world data" applies to pretraining only, since deployment still uses a real demonstration and real cameras. The reliability numbers cover a few simple tasks. The humanoid-hand work is preliminary. — [Humanoids Daily](https://www.humanoidsdaily.com/news/machenta-40-million-instant-robot-learning)
- Quotes: Johns, "Intelligence is not so much about what you can already do, it's about how quickly you can learn to do something new". Rebecca Kaden (USV), "Robots become so much more useful when they can instantly pick up a new task and get to work right away." — [BusinessCloud](https://businesscloud.co.uk/news/machenta-building-frontier-ai-for-robots-raises-30m/)
- Competitive framing: Machenta treats heavy real-world data collection (Physical Intelligence, Skild etc.) as a "trap". — [VentureBurn](https://ventureburn.com/machenta-raises-40-million-seed-robots-without-real-world-data/)

### Inferences
- VDA reads as Instant Policy scaled up. The task is specified by a demo, the model is meta-trained on procedurally randomised sim data, there are no weight updates at deployment, and it runs across embodiments. The move from point clouds to camera images matches the lab's 2026 SynthICL paper (RGB-only synthetic data plus a flow-matching transformer; see §3). That link is my inference. The blog does not state the architecture.
- "No training on site" is accurate only in the sense of no gradient updates. A human demo is still required on site, and the earlier "30 min of extra data" step shows that this was not always true.

### Gaps
- I could not fetch the Imperial News article (403) or the Business Insider original. The investor list beyond Creandum, USV and Hoxton is unverified. No technical report, benchmark or third-party test of VDA exists as far as I found.
- I found no talk transcripts from the founders.

## 2. Instant Policy (Vosylius & Johns): how it works

### Takeaway
Instant Policy (arXiv 2411.12633, ICLR 2025 Oral) encodes the demos, the current observation and the future actions as one heterogeneous graph over point-cloud segment nodes and gripper keypoint nodes. It generates actions by diffusion on the positions of the action-gripper nodes. Training uses about 700K procedurally generated random "pseudo-tasks" (two ShapeNet objects, random object-centred waypoints) in which one rollout of a pseudo-task is the context and another is the target. Results: 0.97 / 0.82 (seen / unseen) on 24 RLBench tasks and 88.75% on 16 real tasks with 2 demos. Main limits are short horizon, the Markov assumption, no collisions or physics, and low precision.

### Cited Findings
**Identity and venue**
- arXiv 2411.12633 (v1 19 Nov 2024, v2 25 Apr 2025). Authors: Vitalis Vosylius, Edward Johns. — [arXiv](https://arxiv.org/abs/2411.12633)
- ICLR 2025 Oral; Best Paper at the ICLR 2025 Robot Learning Workshop; ICLR proceedings pp. 35011-35030. — [Project page](https://www.robot-learning.uk/instant-policy); [ICLR oral](https://iclr.cc/virtual/2025/oral/31789); [proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/5692c7dbc4abcaa50f9ce609819212e5-Paper-Conference.pdf)

**Graph representation** — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- Geometry nodes: a segmented point cloud (2048 points) is reduced by furthest-point sampling to M = 16 nodes. Each node's feature comes from Set Abstraction layers of an occupancy-network encoder that is pretrained and then frozen during policy training. The encoder has 2 SA layers, 512-dimensional features and NeRF-style positional encodings up to 2^9·π. The 8-layer residual MLP occupancy decoder is used only for pretraining.
- Gripper nodes: 6 keypoints on the end-effector, placed at the gripper pose. Each carries a node-type embedding and the open/closed state.
- Edges are directed and of heterogeneous types: scene↔gripper within a timestep, gripper nodes across time within a demo, demo gripper nodes → current gripper nodes, and current gripper nodes → action gripper nodes. The edge attributes are sin/cos encodings of relative 3D position. The whole representation is therefore relative and egocentric to the gripper.
- Three subgraph networks, each a heterogeneous graph transformer (2 layers, hidden 1024, 16 heads × 64, attention per edge type):
  - σ, the local graph, encodes each observation and each imagined action-local graph.
  - φ, the context graph, carries information from the demos into the current gripper nodes. The paper calls this "a clear and meaningful bottleneck… all the relevant information from the context aggregated in a specific set of nodes".
  - ψ, the action graph, carries information to the action nodes, and a 2-layer MLP outputs per-node denoising targets.
- Model sizes tested: 69M, 117M, 178M parameters.

**Diffusion over graphs / action denoising** — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2); [Project page](https://www.robot-learning.uk/instant-policy)
- An action is an SE(3) end-effector displacement plus a binary gripper command, with T = 8 future actions predicted.
- Denoising acts on node positions, not on pose parameters. The network predicts per-node 7-D targets, split into a translation term and a rotation-about-centre term. A DDIM-style update moves the action nodes, then an SVD (Arun et al.) recovers the rigid transform between the old and new node sets, and that transform is applied to the action. Gripper commands are denoised directly.
- Only the action part of the graph is updated during sampling. Two denoising steps already work well.
- The interpretability claim: attention on context edges shifts from the demo's grasp point early in the task to its placement point later.

**Pseudo-demonstrations (simulated training data)** — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- Each sample places two random ShapeNet objects on a plane. A pseudo-task has 2-6 object-centred waypoints, with the gripper opening or closing at chosen waypoints. Interpolation is linear, cubic or spherical. Scenes are rendered with PyRender from 3 simulated depth cameras, at 1 cm / 3° spacing.
- Half the samples are biased toward grasp and pick-place structure; the other half use fully random waypoints.
- Augmentation: local disturbances in 30% of trajectories (to learn recovery) and flipped gripper state in 10% of data points.
- Feasibility and collisions are not enforced. These are kinematic replays, not physics.
- Several rollouts of the same pseudo-task differ in object poses. One or more serve as context and a held-out rollout is the target. "One pseudo-demonstration can serve as context while the model predicts actions for a held-out one." — [Project page](https://www.robot-learning.uk/instant-policy)
- Training: 1-5 demos in context (2 at test), demo length L = 10, horizon T = 8. 2.5M steps, data generated continuously, "roughly equivalent to using 700K unique trajectories". AdamW at 1e-5, fp16, about 5 days on one RTX 3080-Ti.
- The paper's framing: "With In-Context Learning, the model does not need to encode task-specific policies into its weights." The authors call the data pool "virtually limitless".

**Results** — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- RLBench, 24 tasks, 100 rollouts each, against point-cloud versions of BC-Z, Vid2Robot and a GPT2-style baseline:
  - PD++ seen: 0.97 vs 0.59 / 0.60 / 0.65
  - PD++ unseen: 0.82 vs 0.43 / 0.37 / 0.31
  - PD-only: 0.71 vs 0.36 / 0.38 / 0.34
  - PD++ means pseudo-demos plus 20 real RLBench demos for each of 12 of the 24 tasks.
- Real Sawyer with a Robotiq 2F-85, 2× RealSense D415, SAM + XMem++ segmentation, kinesthetic demos, 16 tasks × 10 rollouts: 88.75% vs BC-Z* 34.38%, Vid2Robot* 40.63%, GPT2* 36.88%. The real model was co-fine-tuned with 5 demos from 5 tasks outside the evaluation.
- Novel objects (4 tasks), success by number of context demos: N=1 40%, N=2 52.5%, N=3 85%, N=4 90%. Extra demos with different objects resolve geometric ambiguity. On the project page a box-opening task fails on a new box with one demo and succeeds once demos with other boxes are added. — [Project page](https://www.robot-learning.uk/instant-policy)
- Scaling: validation loss falls with training time and model size. Success rises, then plateaus. 69M→117M is a big gain and 178M a small one, which the authors read as "the need for more diverse and representative data". The paper has no ablation over the amount or diversity of pseudo-data; it says performance is "limited only by available compute… and model capacity".
- Demo length L = 1 is poor. Performance improves up to 2 demos for pose-only generalisation.
- Cross-embodiment: because the state is the end-effector pose plus gripper state, human-hand demos (mapped to a gripper with Mediapipe) transfer directly. — [Project page](https://www.robot-learning.uk/instant-policy)
- Language: a graph transformer maps Sentence-BERT embeddings plus the current local graph onto the bottleneck. It is trained contrastively on a small annotated set with ψ frozen. Only qualitative results are given.

**Failure modes and limitations** — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- Low-tolerance tasks (microwave, umbrella rack) fail through slips.
- Early termination once a condition is met (button pressing).
- No collision avoidance: the robot hits objects such as a lamp.
- Stalling or oscillation, attributed to conflicting demos and "violating the Markovian assumption". The proposed fix is adding past observations to the graph.
- Segmentation errors under occlusion. Strong sensitivity to demo quality.
- On novel geometry the policy sometimes copies the demo motion without reaching the goal.
- Segmented point clouds carry no colour or semantics, so with language the right motion can land on the wrong object.
- Only short-horizon Markovian tasks. No whole-arm control.
- No inference rate is reported. The 25 / 10 Hz figures are demo recording rates.

**Prior work by the same authors**
- Few-Shot In-Context Imitation Learning via Implicit Graph Alignment (Vosylius & Johns, arXiv 2310.12238, CoRL 2023): imitation as conditional alignment between object graphs, giving in-context generalisation to new objects from a few demos. — [arXiv API](https://export.arxiv.org/api/query?search_query=au:Vosylius&max_results=30&sortBy=submittedDate). Instant Policy cites it for consistent object alignment and for projecting noise onto SE(3). — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)

### Inferences
- Why the context gets used: each pseudo-task is a fresh random waypoint sequence relative to random objects. The target trajectory is then unpredictable from the current observation alone; only the context rollout identifies the task. Built-in ambiguity removes the shortcut of memorising tasks in the weights. The paper never says this in "forcing" language. It says the weights need not hold task policies. This mechanism is my reading and matches standard meta-learning logic.
- The 0.71 → 0.82/0.97 jump from adding a little real task data (PD → PD++) shows that pseudo-data alone leaves a real-distribution gap.
- The relational design does three jobs. All positions are relative to the gripper. Context and query share the same node types and edge encodings. The bottleneck sits on the current gripper nodes. Together these let attention align "the same" part of a demo with the current scene, which amounts to soft retrieval and alignment rather than pooled task embeddings.

### Gaps
- OpenReview reviews: the API redirected to a challenge page, so I have no reviewer scores or criticisms.
- The paper has no explicit data-scaling curve (number of pseudo-trajectories vs success). The diffusion step count K of the main model is not stated.

## 3. Follow-ups and the wider Johns-lab lineage (2021-2026), with arXiv IDs

### Takeaway
The lab's line runs in three steps. 2021-24: one-shot imitation by alignment plus replay (Coarse-to-Fine, DOME, DINOBot, retrieval/alignment/replay, MT3). 2023-24: in-context imitation (Implicit Graph Alignment, KAT, R+X, Instant Policy). 2026: synthetic-data in-context learning (SynthICL, Instant-Fold), which feeds Machenta's VDA. MT-π is not from this group (Stanford/Cornell).

### Cited Findings
All IDs below were checked against the arXiv API — [arXiv API: Johns](https://export.arxiv.org/api/query?search_query=au:Johns_Edward&max_results=60&sortBy=submittedDate); [arXiv API: Vosylius](https://export.arxiv.org/api/query?search_query=au:Vosylius&max_results=30&sortBy=submittedDate); [arXiv API: id list](https://export.arxiv.org/api/query?id_list=2606.08154,2606.04269,2511.10110,2503.06831,2501.06994,2403.19578,2407.12957)

**One-shot imitation by alignment + replay**
- 2105.06411 Coarse-to-Fine Imitation Learning: Robot Manipulation from a Single Demonstration (Johns, 2021).
- 2105.11283 Coarse-to-Fine for Sim-to-Real (Valassakis, Di Palo, Johns, 2021).
- 2111.07447 Learning Multi-Stage Tasks with One Demonstration via Self-Replay (Di Palo, Johns, 2021).
- 2204.02863 DOME: Demonstrate Once, Imitate Immediately, learned visual servoing for one-shot IL (Valassakis, Papagiannis, Di Palo, Johns, 2022).
- 2212.06111 Where To Start? Transferring Simple Skills to Complex Environments (Vosylius, Johns, 2022): a graph-based affordance model picks start configurations for pre-learned skills in clutter.
- 2310.12077 One-Shot Imitation Learning: A Pose Estimation Perspective (Vitiello, Dreczkowski, Johns, 2023).
- 2312.12345 On the Effectiveness of Retrieval, Alignment, and Replay in Manipulation (Di Palo, Johns, 2023).
- 2402.13181 DINOBot: Robot Manipulation via Retrieval and Alignment with Vision Foundation Models (Di Palo, Johns, 2024).
- 2503.06831 One-Shot Dual-Arm Imitation Learning (ODIL; Wang, Johns, ICRA 2025): three-stage visual servoing, then replay, with no extra training.
- 2511.10110 Learning a Thousand Tasks in a Day (MT3; Dreczkowski, Vitiello, Vosylius, Johns; Science Robotics 10:eadv7594, 2025). It splits each task into alignment and interaction phases and uses retrieval in both. Across 3,450 real rollouts, the decomposition gives about 10× data efficiency over single-phase BC at fewer than 10 demos per task, and retrieval beats BC in both phases. The lab taught 1,000 tasks in under 24 h of demonstrator time, and a further 2,200 rollouts map the method's limits.

**In-context imitation**
- 2310.12238 Few-Shot In-Context Imitation Learning via Implicit Graph Alignment (Vosylius, Johns, CoRL 2023).
- 2403.19578 Keypoint Action Tokens Enable In-Context Imitation Learning in Robotics (KAT; Di Palo, Johns, RSS 2024): off-the-shelf GPT-4 Turbo does few-shot imitation over keypoint/action tokens, matching or beating diffusion policies in the low-data regime.
- 2407.12957 R+X: Retrieval and Execution from Everyday Human Videos (Papagiannis, Di Palo, Vitiello, Johns, ICRA 2025): a VLM retrieves clips from long unlabelled first-person human video, and KAT then executes in context with no training.
- 2411.12633 Instant Policy (ICLR 2025 Oral), described in §2.
- 2606.08154 SynthICL: Scalable In-context Imitation Learning with Synthetic Data (Qian, Fan, Ren, Wang, Johns, June 2026): RGB-only synthetic data and a flow-matching transformer, with no depth, calibration or real data. Subgoal-image prediction gives precision. 79% average over 16 unseen real tasks with 1 demo.
- 2606.04269 Instant-Fold: In-Context Imitation Learning for Deformable Object Manipulation (Wang, Qian, Johns, CoRL 2026): stage one is temporal contrastive pretraining for deformation-aware features; stage two is a demo-conditioned flow-matching transformer. It infers the folding mode (spatial variation and ordering) from one human demo, is trained entirely in sim, and transfers zero-shot to real. The abstract gives no numbers.

**Related 2025-26 lab papers (not in-context IL)**
- 2408.00178 Adapting Skills to Novel Grasps (Papagiannis, Dreczkowski, Vosylius, Johns, 2024).
- 2410.19693 MILES (Papagiannis, Johns, 2024).
- 2509.06191 OP-Gen / Learning in ImaginationLand (Ren, Johns, 2025).
- 2511.18140 Observer-Actor (Wang, Qian, Fan, Johns, 2025).
- 2510.25769 Neural Stochastic Flows (Kiyohara, Johns, Li, 2025).
- 2609.34010 ZeroBot: generative Real2Sim (Kapelyukh et al., Sep 2026).
- 2609.33982 Test-Time Spatial Reasoning via generative real-to-sim (Kapelyukh et al., Sep 2026).
- Vosylius' Render and Diffuse (2405.18196, with Seo, Uruç, James, 2024) is from a different group (Stephen James).

**Not from this group**
- MT-π, "Motion Tracks: A Unified Representation for Human-Robot Transfer in Few-Shot Imitation Learning" (arXiv 2501.06994), is by Ren, Sundaresan, Sadigh, Choudhury and Bohg (Stanford/Cornell). It predicts 2D image motion tracks from human video plus a few robot demos and reports 86.5% on 4 real tasks.

### Inferences
- Over 2024-2026 the lab moved from point clouds with a frozen geometry encoder and graph diffusion (Instant Policy) to RGB, synthetic data and flow-matching transformers (SynthICL, Instant-Fold). Machenta's image-input VDA fits the second form.
- MT3 shows the lab still treats explicit retrieval plus alignment as a strong prior that beats pooled behaviour cloning at small data. Instant Policy's attention over context edges is a learned, soft version of the same idea.

### Gaps
- I found no graph-based or learned world-model / dynamics paper from Vosylius, Johns or Machenta. Neural Stochastic Flows (SDE modelling) is the nearest, but it is not about manipulation dynamics.
- The arXiv author feed was truncated past about 2021, which does not matter for 2023-2026. Some IDs returned by search engines (2611.x, 2609.36012, "RoboICL… GPT-6") did not come from this group and were not verified, so I excluded them.

## 4. Mechanism lessons and what transfers to a context-conditioned world model for a safety filter

### Takeaway
Four ideas carry over to a dynamics model that reads the robot's own recent interactions in a new scene:
- Generate procedural training "tasks" where the hidden variable (here, physical properties: mass, friction, compliance, support) changes per episode and can only be identified from context.
- Use a relational, gripper- and object-relative graph so context transitions align with the query by geometry.
- Put a bottleneck on the query nodes.
- Grow the context (1 → N interactions) to resolve ambiguity.

Instant Policy's pseudo-data has no physics, so for a world model the procedural generator would have to be a physics simulator with randomised properties. That is the main new cost.

### Cited Findings
- Instant Policy uses no physics: collisions and feasibility are not enforced in pseudo-demos, and failures come from slips and collisions on contact-rich and precise tasks. — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- More context demos resolve ambiguity about geometry (novel objects: 40% → 90% from 1 to 4 demos). — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- The Markov / no-history design causes oscillation, and the authors suggest putting past observations in the graph. — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2)
- Machenta randomises "objects, tasks, configurations, environments, demonstrations and embodiments" in sim under a meta-learning objective. — [Machenta blog](https://machenta.com/blog/instant-robot-learning)
- Evaluation style: many-task success rates with held-out (unseen) tasks, a sweep over the number of context demos, and long self-resetting reliability runs. — [arXiv HTML v2](https://arxiv.org/html/2411.12633v2); [Machenta blog](https://machenta.com/blog/instant-robot-learning)
- Retrieval plus alignment beats pooled BC at small data (MT3). — [arXiv API](https://export.arxiv.org/api/query?id_list=2511.10110)

### Inferences (all mine, not from the sources)
- **Built-in ambiguity is the core lesson.** In Instant Policy the task is random per episode, so the context is necessary. For a world model, sample object mass, friction, centre of mass, restitution and support compliance per episode, so the next-state prediction for the query action cannot be made without the context transitions. The "perturbed copies" idea already in this project matches this. Check that context is used the same way they do: sweep the number of context interactions and test on held-out property ranges. Also run a shuffled- or mismatched-context control. Instant Policy does not report that control, but it is the cleanest test.
- **Context = (state, action, next state) transitions from the robot's own recent pushes and grasps in the scene**, not demos. Graph form: object-segment nodes plus gripper nodes per timestep, with temporal edges and context→query edges carrying relative-position encodings. The query graph holds the planned action. The output is denoised future object-node positions, using the same SVD-to-SE(3) trick per object to keep rigid-body motion consistent. This maps onto Instant Policy's σ/φ/ψ split, with ψ predicting object nodes instead of action nodes.
- **Bottleneck as an adaptive latent.** φ squeezes the context into the current gripper nodes. For a world model, squeeze it into per-object property latents. That gives an inspectable "context vector" (cf. RMA-style latents), which can be probed against the true sim properties.
- **Contact and precision are the weak spot.** Instant Policy's documented failures are on exactly what a safety filter cares about (slips, collisions, low tolerance). Geometry-only frozen features from a pretrained occupancy network carry no dynamics. Whatever encoder is used must be trained on dynamics-relevant targets.
- **Two-step denoising** shows graph diffusion can be fast enough for an online filter. Rollout cost grows with horizon, though, and they report no inference Hz.
- **Retrieval vs pooling.** Attending over individual context transitions (soft retrieval) suits rare events better than averaging them into one task vector, since a topple-revealing interaction should dominate. This follows MT3's finding that retrieval beats BC.
- **Sim-only pretraining with real context** is the commercial bet (VDA). For the safety filter that would mean a sim-meta-trained dynamics model adapted on site purely through context from the robot's own first contacts. "Zero-shot" then means no gradient steps, not no real data.

### Gaps
- I found no published Johns-lab or Machenta work that applies in-context learning to dynamics or world models, so every transfer above is untested inference.
- There is no evidence on how many context interactions a physics-property-identifying graph model would need, or whether diffusion over object nodes stays stable over multi-step rollouts.
