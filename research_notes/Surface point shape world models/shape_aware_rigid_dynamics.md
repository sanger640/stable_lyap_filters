# Shape-aware learned simulators for rigid-body contact dynamics

Scope note: every item under "Cited Findings" was read in the linked source during this session (arXiv abstract/HTML, ar5iv, PMLR, or search-result summaries of those pages, flagged where it came from a search snippet). Numbers are as reported by the authors. "Inferences" are my reasoning for an object-token transformer world model (0.1 s steps, 2 s rollouts, 12-number box summary per object) and are not claims from the papers.

## Q1. FIGNet family (DeepMind): mesh faces, object nodes, SDFs

### Takeaway
FIGNet's main idea is that rigid contact happens between *faces*, not vertices. Face-face collision edges plus one virtual object node per object give about 4x lower translation error than node- or particle-based GNNs, with far fewer edges. FIGNet* drops the intra-surface edges, so the only shape signal is contact geometry plus the object node, and it scales to 1,030 scanned meshes (MOVi-C). SDF-Sim swaps face tests for learned per-object SDF queries, trading a little accuracy (about 20-30% more error) for scale. Training is about 1M steps on 8 TPUs or A100s over 1,500 trajectories. All of these are deterministic, state-based, and mostly checked against simulators, not real toppling.

### Cited Findings
**FIGNet: "Learning rigid dynamics with face interaction graph networks"** (Allen, Rubanova, Lopez-Guevara, Whitney, Sanchez-Gonzalez, Battaglia, Pfaff; arXiv 2212.03574, Dec 2022. The arXiv page names no venue. The task brief says ICLR 2023, which I did not verify on OpenReview.)
- Existence and headline claims: "around 4x more accurate" than learned node- and particle-based methods on complex shape interactions, and "8x more computationally efficient on sparse, rigid meshes". It can also learn frictional dynamics from real data — [arXiv abs](https://arxiv.org/abs/2212.03574)
- Representation:
  - Mesh nodes carry finite-difference velocities, static object properties and a kinematic flag. Mesh edges carry relative displacement in the current and reference mesh.
  - One virtual object node per object connects both ways to all of that object's mesh nodes. It gives long-range communication and "only communicates with nodes on the surface of the object."
  - [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Face-face collision edges:
  - Added between faces of different objects within radius d_c, found with a BVH. Each edge has 3 sender and 3 receiver nodes.
  - Features: the displacement between closest points, each face's node vectors relative to its closest point, and both face normals. Nodes are sorted by distance to the closest point so the model stays permutation-equivariant.
  - 10 message-passing steps with unshared weights. The decoder predicts acceleration, integrated as x^{t+1} = a + 2x^t − x^{t−1}.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Why face-face beats node-node:
  - Node-based models detect a collision only when nodes come within d_c. On a sparse mesh, a face can hit another face or edge far from any node, so the contact is missed and objects interpenetrate. MGN at d_c = 0.1 on MOVi-A "often" interpenetrates.
  - Raising d_c (MGN-LargeRadius, d_c = 1.5) or densifying into particles (DPI) makes collision tests grow quadratically. DPI-Reimplemented uses about 4,000 nodes per simulation versus about 1,500 in the mesh.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Accuracy:
  - On MOVi-B, FIGNet has "4x lower translation RMSE, and 2x lower rotation RMSE" than the baselines — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - Search-snippet numbers from Table K.1: MOVi-B translation 0.127 ± 0.006 and rotation 13.99 ± 0.46, against DPI-Reimplemented 0.368 ± 0.057 and MGN-LargeRadius 0.460 ± 0.045. MOVi-A translation is 0.115 ± 0.008 — [search summary of 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - Penetration, as a distance ratio to PyBullet ground truth: MOVi-A FIGNet 1.037 ± 0.033 vs MGN 4.613 ± 0.143. MOVi-B FIGNet 1.121 ± 0.034 vs MGN 5.614 ± 0.473 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - Ablations: removing face-face edges hurts both datasets. Removing the object node barely matters on MOVi-A (primitives) but hurts MOVi-B (complex shapes) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Datasets:
  - Kubric MOVi-A has 3–10 cubes, spheres or cylinders, with 51–64 nodes each. MOVi-B adds 11 shapes (teapots, gears, torus knots) with up to several thousand nodes.
  - Splits are 1,500 train, 100 validation and 100 test trajectories of 96 steps. MOVi-C (1,030 Google Scanned Objects) is used only to test generalisation.
  - Ground truth comes from PyBullet.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Generalisation to unseen shapes:
  - Trained on only cubes, cylinders and spheres (MOVi-A), FIGNet beats baselines that were trained directly on MOVi-B.
  - Trained on MOVi-B and tested on unseen MOVi-C scanned objects, it has 2–4x lower translation and rotation error than baselines.
  - Unseen inclined, curved and concave floors are shown qualitatively only.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Real data (MIT Pushing):
  - Trained on only 128 real trajectories, FIGNet beats tuned MuJoCo, tuned PyBullet and the Lynch (1992) analytic pushing model.
  - The authors attribute the rotation gains to better torsional friction. Error is reported as a percentage of a zero-motion baseline.
  - MuJoCo needed 1,000 substeps and friction tuning.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Training and stability:
  - 1M steps, batch 128, 8 TPUs, Adam with learning rate decaying from 1e-3 to 1e-4. MLPs have 2×128 layers with LayerNorm. History is h = 2.
  - Random-walk noise on inputs keeps long rollouts stable, and scenes get random Z-rotation augmentation.
  - **Shape matching at inference** projects predicted nodes back to a rigid transform.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Stated limitations: a deterministic loss, which "may struggle with highly stochastic or chaotic systems"; unclear scaling to millions of faces; needs state, not pixels; real experiments used tracked state — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)

**FIGNet\*: "Scaling Face Interaction Graph Networks to Real World Scenes"** (Lopez-Guevara, Rubanova, Whitney, Pfaff, Stachenfeld, Allen; arXiv 2401.11985, 2024, no venue on the page)
- Change: removes the node-node surface edges, which are often more than 50% of FIGNet's edges. It keeps the object-node edges and face-face collision edges. The authors argue collision edges already capture local geometry at contact, and the object node spreads that information over the whole rigid body — [ar5iv](https://ar5iv.labs.arxiv.org/html/2401.11985)
- RMSE after 50 rollout steps:

  | Dataset | Model | Translation (m) | Rotation (deg) | Memory (MiB) | Edges |
  |---|---|---|---|---|---|
  | MOVi-B | FIGNet | 0.14 | 14.99 | 63.4 | 24,514 |
  | MOVi-B | FIGNet* | 0.13 | 15.96 | 50.1 | 8,630 |
  | MOVi-C | FIGNet | out of memory, even on 16 A100s | | | |
  | MOVi-C | FIGNet* | 0.18 | 19.82 | 71.8 | 11,401 |

  Higher error on MOVi-C is attributed to more complex shapes — [ar5iv](https://ar5iv.labs.arxiv.org/html/2401.11985)
- Discrepancy: the FIGNet paper's MOVi-B translation is 0.127 (search snippet), while this paper reports 0.14 for FIGNet. They may be different runs or reimplementations — [ar5iv 2401.11985](https://ar5iv.labs.arxiv.org/html/2401.11985), [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Mesh quality:
  - Low-quality meshes of about 1k faces give implausible results in FIGNet, such as an orange passing through a basket.
  - FIGNet* degrades more gracefully but is still affected at about 1% of faces kept.
  - Noisy meshes extracted from a NeRF, for example with a missing bottom face, still gave "usable" rollouts.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2401.11985)
- Real scenes:
  - Pipeline: NeRF, then XMem masks, then marching cubes, then decimation, then FIGNet*.
  - Results are **qualitative only**, with no real ground-truth dynamics.
  - Mass, friction and restitution are not inferred; defaults are used.
  - Only one active object is simulated per rollout. No robot experiments.
  - [ar5iv](https://ar5iv.labs.arxiv.org/html/2401.11985)

**SDF-Sim: "Learning rigid-body simulators over implicit shapes for large-scale scenes and vision"** (Rubanova, Lopez-Guevara, Allen, Whitney, Stachenfeld, Pfaff; arXiv 2405.14045, May 2024, no venue stated)
- Representation:
  - One learned SDF MLP per object (8 layers × 128 units), frozen during simulation.
  - Graph nodes: an object node plus surface nodes. There are no surface-surface edges.
  - A collision edge links a surface node to the *opposing object node* when that node's SDF value is within D. Edge count is O(I·K) instead of O(K²) for face-face methods.
  - The closest point is y* = y − f(y)∇f(y), which costs one forward and one backward pass per node instead of BVH triangle tests.
  - 10 message-passing steps, Euler integration, then shape matching.
  - [arXiv HTML](https://arxiv.org/html/2405.14045)
- Accuracy and cost vs FIGNet*, over 50-step rollouts:

  | Dataset | Model | Translation RMSE (m) | Rotation (deg) | Peak memory (MiB) | Runtime per step (ms) |
  |---|---|---|---|---|---|
  | MOVi-B | FIGNet* | 0.13 | 15.94 | 63.8 | 0.22 |
  | MOVi-B | SDF-Sim | 0.16 | 18.03 | 38.8 | 0.14 |
  | MOVi-C | FIGNet* | 0.18 | 19.68 | 75.9 | 0.30 |
  | MOVi-C | SDF-Sim | 0.24 | 23.15 | 43.4 | 0.17 |

  - The 0.24 m error is about 4.9% of the 4.92 m mean object travel on MOVi-C.
  - MOVi-B/C: 3–10 objects, 100 steps (2 s), 1,500/100/100 train/validation/test split. MOVi-C has 930 scanned objects with up to 101k triangles.
  - [arXiv HTML](https://arxiv.org/html/2405.14045)
- Scale:
  - Trained on about 10 objects per scene, it runs 512 spheres in a bowl on one V100. FIGNet runs out of memory above 140 objects and FIGNet* above 160.
  - Extra-large scenes: 300 shoes (851k nodes) and 380 MOVi-C objects (1.1M nodes).
  - [arXiv HTML](https://arxiv.org/html/2405.14045)
- Robustness to shape error:
  - SDF networks of 32, 64 or 128 units fit shapes with different accuracy, but simulator error is similar across sizes. The authors suggest the simulator compensates for SDF noise.
  - Using exact mesh unsigned distance gives 0.23 translation RMSE vs 0.24 for the learned SDF.
  - [arXiv HTML](https://arxiv.org/html/2405.14045)
- Cost:
  - Simulator: 1M steps on 8 A100s, batch 8, about 5 days.
  - SDFs: about 18 h on a V100 per MOVi-C mesh (400k iterations each).
  - [arXiv HTML](https://arxiv.org/html/2405.14045)
- Limitations:
  - Each new shape needs its own SDF; amortised multi-shape SDFs are left to future work.
  - Slightly worse than FIGNet* on small scenes. The authors position it for "scale over physical accuracy" uses such as animation.
  - Eikonal regularisation over-smoothed shapes.
  - [arXiv HTML](https://arxiv.org/html/2405.14045)

**"Graph network simulators can learn discontinuous, rigid contact dynamics"** (Allen, Lopez-Guevara, Rubanova, Stachenfeld, Sanchez-Gonzalez, Battaglia, Pfaff; CoRL 2022, PMLR v205 pp. 1157–1167)
- **ID correction:** this paper is *not* arXiv 2212.03574, which is FIGNet. I found no arXiv listing for it; the PMLR page is the canonical record — [PMLR](https://proceedings.mlr.press/v205/allen23a.html)
- Claim: general-purpose GNN simulators "with no contact-specific assumptions" can learn contact discontinuities. On real cube tossing they match trajectories more closely than "highly engineered robotics simulators", with only 8–16 training trajectories — [PMLR](https://proceedings.mlr.press/v205/allen23a.html)
- The code repository (JAX, `gnn_single_rigids`) ships weights trained on 256 real ContactNets cube tosses and warns they are unlikely to transfer to other datasets (per search summary) — [GitHub](https://github.com/deepmind/gnn_single_rigids)

**Later FIGNet-based work outside DeepMind**
- Action-conditioned FIGNet (Yi, Hertzberg, Atzmueller; DFKI; arXiv 2509.12151, Sep 2025, preprint) — [arXiv HTML](https://arxiv.org/html/2509.12151v1)
  - Adds per-object "world" nodes carrying a 6-D wrench on the tool, connected to mesh nodes. Reaction force and torque are decoded from those edges.
  - Simulated peg insertion with MPC: 70% success vs 85% with the MJX ground-truth simulator. An unseen circular peg also reached 70%.
  - Real UR10e, about 9 h of data (400k training steps): 100-step position RMSE 3.18 mm vs 8.08 mm for tuned MuJoCo; orientation 0.866 vs 1.84 rad; force error 0.92 vs 3.68 N.
  - About 2x slower than MJX inside MPC. Fine-tuning gave marginal gains.
- Few-Shot Neural Differentiable Simulator (Huang et al.; NUS; arXiv 2603.06218, Mar 2026, preprint) — [arXiv HTML](https://arxiv.org/html/2603.06218v1)
  - FIGNet-style mesh GNN with Coal GJK/EPA contact detection and shape matching at inference.
  - Uses about 33 real trajectories to identify MuJoCo contact parameters, then generates about 3,000 synthetic trajectories to train the GNN. Training on augmented real data alone was worse.
  - Cubes only; no quantitative test on unseen shapes.

### Inferences
- The FIGNet* finding matters most for our design. Shape enters only through (a) contact-local geometry on collision edges and (b) a per-object node that pools its surface nodes; surface-surface edges were unnecessary for rigid bodies. A token transformer with a per-object token, a set of surface-point tokens or features, and a pairwise "nearest surface points + normals" contact feature is a close analogue.
- The MOVi errors are not small in absolute terms: about 0.13–0.24 m translation and 15–23° rotation after 50 steps (1 s) in scenes with about 5 m of travel. These are chaotic tossing scenes, not slow manipulation. They do not tell us how well these models classify topple vs no-topple, our failure label. No source here reported a topple or stacking classification metric.
- The ablation where the object node "matters on MOVi-B but not MOVi-A" matches our symptom: box summaries suffice for primitives, but complex or scanned shapes need a whole-object shape channel.
- All of these models use explicit rigid-body projection (shape matching), training noise, and ground-truth meshes or SDFs. Our model already predicts poses directly, so rigidity holds by construction. Adding surface points as *inputs* (a body-frame point set transformed by the predicted pose) keeps that property.

### Gaps
- I did not obtain FIGNet's exact MIT-pushing percentages or its runtime table; the full PDF was over 10 MB and the ar5iv text was truncated.
- I could not verify the ICLR 2023 acceptance on OpenReview; the arXiv page lists no venue.
- No source reports topple-detection or stacking-stability accuracy for FIGNet-family models, and none tests stochastic or ensemble variants.
- I found no 2025–2026 DeepMind rigid-simulator follow-up beyond SDF-Sim (May 2024) in this session's searches. That is absence of evidence, not evidence of absence.

## Q2. Particle- and point-based learned dynamics: which handle rigid objects, and how rigidity is enforced

### Takeaway
Particle methods (DPI-Net, GNS lineage, VPD, AdaptiGraph, Particle-Grid) are mostly built and tested for deformables, fluids and granular media. Rigid objects appear mainly as simple boxes pushed in 2D, or as rigid MOVi scenes scored only with image metrics. Rigidity is either enforced afterwards (shape matching to a rigid transform) or left to the network. In FIGNet's direct comparison, dense particle models are both less accurate and more expensive on rigid contact.

### Cited Findings
- DPI-Net: "Learning Particle Dynamics for Manipulating Rigid Bodies, Deformable Objects, and Fluids" (Li, Wu, Tedrake, Tenenbaum, Torralba; ICLR 2019; arXiv 1810.01566) — [arXiv abs](https://arxiv.org/abs/1810.01566)
  - Particles of the same type share dynamics, which the authors say gives a strong inductive bias and adaptation from a few observations.
  - Tested on manipulation in sim and real; the abstract highlights fluids and deformable foam.
  - The abstract does not describe the rigid-body mechanism.
- DPI on rigid meshes, in FIGNet's comparison — [ar5iv FIGNet](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - "DPI-Reimplemented" needs dense particles: about 4,000 nodes vs about 1,500 mesh nodes, with d_c = 0.5 on MOVi-A and 0.25 on MOVi-B.
  - Its MOVi-B translation error is about 3x FIGNet's (0.368 vs 0.127, from a search-snippet summary of the same paper).
- MeshGraphNets, as a rigid-contact baseline: node-node collision edges within d_c either miss contacts and interpenetrate at small d_c, or blow up edge counts at large d_c. Penetration ratio is about 4.6–5.6x PyBullet's, vs about 1.04–1.12x for FIGNet — [ar5iv FIGNet](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Visual Particle Dynamics (VPD): "Learning 3D Particle-based Simulators from RGB-D Videos" (Whitney, Lopez-Guevara, Pfaff, Rubanova, Kipf, Stachenfeld, Allen; arXiv 2312.05359, Dec 2023) — [arXiv abs](https://arxiv.org/abs/2312.05359), [arXiv HTML](https://arxiv.org/html/2312.05359)
  - Representation: a UNet encoder whose features are unprojected from RGB-D into about 2^14 latent particles. A hierarchical GNN with abstract nodes, and a NeRF-style renderer, trained end to end with a pixel loss. No ground-truth geometry or particle tracks are used.
  - Data: MuJoCo block tosses (256 trajectories) and Kubric MOVi-A/B/C (350 training trajectories, 3 objects).
  - PSNR, VPD vs SlotFormer: MOVi-A 29.01 vs 30.93, MOVi-B 27.19 vs 28.81, MOVi-C 23.14 vs 22.37, MuJoCo Block 33.08 vs 32.54. VPD wins clearly only on deformables.
  - **Only PSNR and SSIM are reported, with no physical metrics** (contact, penetration, pose error).
  - Rigidity is not explicitly enforced.
  - Trained with 6-step unrolls and evaluated on 32-step rollouts. Blurs over long rollouts and needs RGB-D.
- AdaptiGraph (Zhang, Li, Hauser, Li; RSS 2024; arXiv 2407.07889) — [arXiv HTML](https://arxiv.org/html/2407.07889v1), [RSS proceedings](https://roboticsproceedings.org/rss20/p010.html)
  - A property-conditioned graph-based neural dynamics model (GBND) over four materials: rope, granular, rigid box and cloth.
  - Rigid boxes: farthest-point-sampled particles and a single-particle pusher. The conditioning property is the 2D centre of pressure; friction is held fixed.
  - Box data comes from **Pymunk (2D)**: 1,000 single-push episodes, boxes 150–300 × 50–200 mm, 200 test objects.
  - Adaptation cuts box prediction error by 90.8%. In the real world, the centre of pressure was estimated for a sugar box and a cracker box within about 5 of 10 interactions.
  - The page does not describe how rigidity is enforced.
- Particle-Grid Neural Dynamics (Zhang, Li, Hauser, Li; RSS 2025; arXiv 2506.15680) — [arXiv](https://arxiv.org/html/2506.15680v2), [RSS 2025](https://roboticsproceedings.org/rss21/p036.html)
  - Object particles plus a fixed spatial grid, coupled with 3D Gaussian splatting for rendering.
  - Tested on ropes, cloth, stuffed animals and paper bags from sparse-view RGB-D.
  - I found no evidence of rigid-object experiments.
  - A later paper (GaussTwin, arXiv 2603.05108) notes, per a search snippet, that shape matching with oriented particles gains rigid tracking at the cost of deformable ability — [arXiv 2603.05108](https://arxiv.org/pdf/2603.05108)
- Shape matching (projecting predicted particle or node positions onto the best rigid transform) is the standard rigidity mechanism in the mesh family:
  - FIGNet: [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - SDF-Sim: [arXiv HTML](https://arxiv.org/html/2405.14045)
  - Few-Shot Neural Differentiable Simulator: [arXiv 2603.06218](https://arxiv.org/html/2603.06218v1)

### Inferences
- For rigid contact, the evidence favours sparse surface samples with explicit contact features over dense particles. Dense particles cost quadratically more and still trail face-based contact on accuracy.
- VPD and Particle-Grid matter mainly as perception routes (RGB-D to particles). They are not evidence that particle models predict rigid topples well; none reports rigid-body physical accuracy.
- Our transformer predicts poses directly, so it does not need particle-level rigidity enforcement. Taking the lesson without the cost means using points only as a *shape descriptor or contact feature*, not as dynamic state.

### Gaps
- Not verified this session, so I make no numeric claims: GNS (Sanchez-Gonzalez et al. 2020, ICML), RoboCraft, 3D-IntPhys, and "GBND / Gaussian-based dynamics" as a separate paper. AdaptiGraph uses "GBND" for graph-based neural dynamics.
- DPI-Net's rigid-body mechanism (I believe it uses shape matching and hierarchical particles) is from memory and not confirmed in the abstract I read.
- I found no particle-model paper that reports topple or stacking-failure metrics on rigid objects.

## Q3. Point-cloud and shape-latent rigid dynamics for manipulation, and evidence on unseen shapes

### Takeaway
The clearest shape-to-dynamics evidence with **toppling** is Rempe et al. (WACV 2020): a PointNet embedding of a 1,024-point cloud feeds an LSTM that predicts pose deltas and a stability flag. It generalises to held-out shape categories (rollout errors under 1.2 cm and 4°), but topple classification is weak (F1 = 0.64) and it covers only a single object sliding on a plane. Large point-flow world models (PointWorld, 2026) generalise across real scenes but report pushing only, not toppling. Action-conditioned FIGNet shows mesh-based contact generalising to an unseen peg shape in MPC.

### Cited Findings
- Rempe, Sridhar, Wang, Guibas, "Predicting the Physical Dynamics of Unseen 3D Objects" (WACV 2020; arXiv 2001.06291) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2001.06291), [CVF](https://openaccess.thecvf.com/content_WACV_2020/papers/Rempe_Predicting_the_Physical_Dynamics_of_Unseen_3D_Objects_WACV_2020_paper.pdf)
  - Architecture:
    - Input is a 1,024-point cloud. A PointNet shape encoder (pretrained on ModelNet40, fine-tuned) computes the shape feature *once*.
    - An LSTM (1,024 hidden units) takes the velocities plus the shape feature and outputs 13 values per step: Δposition, rotation, linear velocity, angular velocity, and a binary stability flag. It rolls out on its own predicted velocities.
  - Data and training:
    - 793 shapes and 65,715 Bullet simulations: boxes, cylinders, and ShapeNet bottles, mugs, trashcans and speakers.
    - Sampled at 15 Hz and trained on 15-step (1 s) sequences. "Toppled" means tilt above 45°.
  - Results:
    - Rollout errors stay under 1 cm and 2.5° within a category, and under 1.2 cm and 4° on held-out categories.
    - **Topple classification F1 is 0.64** on boxes, cylinders and bottles. Toppling is called stochastic, and evaluation focuses on non-toppling sequences.
    - The memoryless MLP is about 3x worse than the LSTM.
    - Beats HRN on box sliding: 0.51 cm and 0.36° vs 1.99 cm and 2.73°.
    - Real data: trained on 56 motion-capture box trials.
  - Limitations: a single object on a plane, with **no object-object contact**.
- Earlier version: "Learning Generalizable Physical Dynamics of 3D Rigid Objects" (arXiv 1901.00466). PointNet features predict the final resting pose and rotation after an impulse, and the authors report accurate predictions for unseen geometries (per search summary) — [arXiv](https://arxiv.org/abs/1901.00466)
- PointWorld (Huang, Chao, Mousavian, Liu, Fox, Mo, Fei-Fei; arXiv 2601.03782, Jan 2026) — [arXiv HTML](https://arxiv.org/html/2601.03782)
  - Representation: a full-scene point cloud with frozen DINOv3 features. The robot is represented as gripper surface points (about 300–500) moved by forward kinematics.
  - Model: a Point Transformer V3 backbone (50M–1B parameters) predicts per-point 3D displacements in chunks of 10 × 0.1 s.
  - Data: about 500 h (DROID real plus BEHAVIOR-1K sim). The paper says about 2M trajectories in the abstract and about 22M in Section 4, an internal inconsistency.
  - Accuracy (ℓ2 error on moving points over 1 s): 0.0315 m in-domain on DROID, 0.0305 m zero-shot on a held-out lab.
  - Sim-only pretraining does not transfer zero-shot to real.
  - Design findings: gripper point flows beat end-effector and joint inputs, and chunked prediction drifts less than autoregressive rollout.
  - Rigid tasks are non-prehensile pushes of a tissue box and a book. **No toppling tests**, and no tests on unseen object categories.
  - Listed limitations include no explicit physics priors and the correlation-vs-causation problem.
- Action-conditioned FIGNet (arXiv 2509.12151): mesh face-face contact generalised to an unseen circular peg in MPC (70% success, same as seen pegs) and beat tuned MuJoCo on real UR10e predictions — [arXiv HTML](https://arxiv.org/html/2509.12151v1)
- FIGNet on real planar pushing: beat tuned MuJoCo and PyBullet with 128 real trajectories — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)

### Inferences
- Rempe et al. is the closest published analogue to "box summary to point-cloud embedding". It suggests a **global** PointNet embedding gives good continuous pose prediction on unseen categories, but only moderate topple discrimination (F1 0.64). A global shape vector alone may not fix our scanned-mesh topple misses. Topples depend on support-polygon and contact geometry, which FIGNet-style pairwise contact features expose explicitly.
- PointWorld's chunked prediction at 10 × 0.1 s matches our step size and horizon well. Its finding that chunking drifts less than autoregression is relevant to our 2 s self-rollouts, though it was shown for point flows, not object poses.
- Practical design suggested by the combined evidence (my inference, not a tested result):
  - Keep pose tokens, and add per-object surface points in the body frame (K ≈ 64–256) encoded by a small PointNet or set transformer into the object token. This is the object-node analogue.
  - Add per-pair contact features computed from the posed point sets at each predicted step: nearest-point displacement, approximate normals, and support-region extent relative to the centre of mass. This is the face-face edge analogue.
  - This mirrors FIGNet*'s two ingredients without a mesh BVH.

### Gaps
- Not verified this session, so no claims: "Neural Contact Fields" (Higuera et al., tactile contact localisation), dynamics-guided diffusion, SE(3)-equivariant point-cloud pushing models, SlotFormer's own rigid metrics, DensePhysNet and Push-Net.
- I found no paper that directly compares box-summary versus point-cloud shape inputs for topple prediction among multiple contacting objects. That is the exact comparison we need, and it appears untested in this literature.
- PointWorld's per-task real-robot success rates were in a figure and not extracted.

## Q4. Cross-cutting: data scale, training cost, rollout stability, and what failed

### Takeaway
Mesh-GNN simulators need about 1,500 simulated trajectories, or about 128 real pushes, and about 1M training steps on 8 accelerators. Stable rollouts depend on input noise, rigid projection, and a short state history. The recurring failures are interpenetration with node-only contact, out-of-memory errors on detailed meshes, implausible results on over-decimated meshes, deterministic models in chaotic regimes, and almost no quantitative real-world validation of complex-shape contact.

### Cited Findings
- Data and training cost:
  - FIGNet: 1,500 training trajectories, 1M steps, batch 128, 8 TPUs — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - SDF-Sim: 1M steps on 8 A100s, about 5 days, plus about 18 h of V100 time per shape SDF — [arXiv HTML](https://arxiv.org/html/2405.14045)
  - CoRL 2022 GNS: 8–16 real cube tosses suffice to beat engineered simulators — [PMLR](https://proceedings.mlr.press/v205/allen23a.html)
  - Rempe et al.: 65,715 simulations over 793 shapes — [ar5iv](https://ar5iv.labs.arxiv.org/html/2001.06291)
  - PointWorld: about 500 h — [arXiv HTML](https://arxiv.org/html/2601.03782)
- Stability tools:
  - Random-walk input noise, history h = 2, and shape matching (FIGNet) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
  - Gaussian input noise in SDF-Sim — [arXiv HTML](https://arxiv.org/html/2405.14045)
  - Chunked rather than autoregressive prediction (PointWorld) — [arXiv HTML](https://arxiv.org/html/2601.03782)
- Mesh detail vs memory:
  - FIGNet runs out of memory on MOVi-C even with 16 A100s, and is implausible on about 1k-face meshes. FIGNet* fixes this by dropping surface edges — [ar5iv](https://ar5iv.labs.arxiv.org/html/2401.11985)
  - SDF-Sim simulator error is insensitive to SDF fit quality — [arXiv HTML](https://arxiv.org/html/2405.14045)
- Determinism: FIGNet's authors flag deterministic training as a risk for chaotic systems — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Rempe et al. call toppling stochastic and evaluate mostly non-toppling sequences — [ar5iv](https://ar5iv.labs.arxiv.org/html/2001.06291)

### Inferences
- The insensitivity to SDF fit and mesh decimation (within limits) suggests a coarse surface sample of a scanned mesh, roughly 100 points, may carry most of the dynamically relevant shape. The FIGNet* failure at about 1% of faces kept marks the lower bound. A point-count sweep on our scanned-mesh topple set would be a cheap, decisive test.
- None of these papers addresses rare-branch or topple outcome prediction as a classification problem. Our metric (fraction of failures caught) is stricter than their pose RMSE. A shape upgrade should be judged on our failure-catch rate per shape class (boxes vs scanned meshes), not on pose error.

### Gaps
- I found no quantitative real-world validation of complex-shape rigid contact for any learned simulator here. FIGNet* real scenes are qualitative only, and the real-data results are cubes, planar pushes or pegs.
- Training cost for transformer-style object-token models with point inputs on rigid contact is not reported in these sources.
