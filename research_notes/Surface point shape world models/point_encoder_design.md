# Point-cloud shape encoders for contact-rich rigid-body world models: design evidence

Scope: design evidence for a world model that describes each object by about 128 body-frame surface points instead of a 12-number box summary, inside an object-token transformer that predicts pose and velocity at 0.1 s steps over 2 s rollouts. The target is rare neighbour topples (tilt > 20 deg). Status of the current model (given in the brief, not checked by me): it catches 0.44 of failures on scanned-mesh objects versus 0.68 on boxes and cylinders, and it treats meshes as more stable than they are.

Method: 30 web searches and fetches, run 2026-12-03. For each paper I checked the arXiv ID or venue on the abstract page. Numbers come from the paper text as rendered by arXiv/ar5iv HTML, read through a summarising fetch tool. Exact table values should therefore be checked against the PDF before they go into a paper. Inferences are kept apart from what the sources say.

---

## 1. Global shape embedding vs local geometry (patches, k-NN, contact edges)

### Takeaway
I found no paper that runs a clean head-to-head between global and local shape encoders on topple or stability prediction. The strongest learned-simulator evidence favours models where contact is computed from local geometry. FIGNet's face-to-face contact edges are 2-4x more accurate than node/particle baselines and generalise to unseen shapes. The best recent transformer, RigidFormer, sits in between: one token per object for the transformer, plus local point features pooled around a few anchor points. Pure global pooling works for single-object dynamics (Rempe et al.) but has not been shown to work for multi-object contact.

### Cited Findings
- **FIGNet** (Allen, Rubanova, Lopez-Guevara, Whitney, Sanchez-Gonzalez, Battaglia, Pfaff; arXiv 2212.03574, Dec 2022; the arXiv page lists no venue, though the paper is widely cited as ICLR 2023). The abstract says it is "around 4x more accurate in simulating complex shape interactions" and "8x more computationally efficient on sparse, rigid meshes" than node-based GNN simulators. — [arXiv 2212.03574](https://arxiv.org/abs/2212.03574)
- FIGNet on MOVi-B (complex meshes): "4x lower translation RMSE, and 2x lower rotation RMSE compared to other models." — [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- Why node/particle contact fails, per FIGNet: node-based models miss collisions "when collisions occur on faces far from nodes." A small collision radius lets objects interpenetrate, and a large radius (1.5) causes "an explosion in the number of collision edges." Penetration relative to PyBullet on MOVi-B is 1.121 for FIGNet, 3.813 for MGN-LargeRadius and 5.614 for MGN. A particle representation (DPI) needs about 4000 nodes per MOVi-B scene versus about 1500 mesh nodes. — [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- FIGNet generalisation to unseen shapes:
  - Trained on MOVi-A (only 3 shapes: cubes, cylinders, spheres) and tested on MOVi-B, it has 2-4x lower translation and rotation error than the baselines. Its MOVi-B translation error is "better than any baseline models trained directly on the MOVi-B dataset."
  - Trained on MOVi-B and tested on MOVi-C (scanned household objects never seen in training), it again has 2-4x lower error.
  - [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- FIGNet contact-edge features: displacement between the closest points of the two faces, vectors from each face vertex to the closest point, both face normals, and the norms of these vectors. The features are translation-equivariant, and node order is sorted for permutation equivariance. — [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- **RigidFormer** (Dou, Guo, Wu, Roble, Stuyck, Matusik; arXiv 2605.09196v2, dated Nov 2026; no venue listed).
  - Each object is a variable-size point set (mesh vertices). Each point gets a 12-dimensional feature: nearest-distance displacement to other objects or the ground, velocity, offset from the first frame, and physics parameters. A shared PointNet-style encoder pools these into one token per object, and the transformer attends over object tokens. Four anchors per object, chosen by farthest-point sampling, carry the state, and "Anchor-Vertex Pooling" adds local point features around each anchor.
  - MOVi-B, 100 frames: 0.108 m / 12.65 deg, versus 0.176 m / 17.91 deg for HopNet. It runs at 83.6 FPS versus 3.0 for FIGNet.
  - Zero-shot on MOVi-C (518 scanned objects): position error about 8-18% lower than HopNet.
  - [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)
- RigidFormer encoder ablation (Appendix L.2): swapping in a PointNet++ set-abstraction (local-hierarchy) encoder gives 0.114 m / 13.66 deg versus 0.108 m / 12.65 deg. It "does not improve on the hierarchical encoder." — [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)
- The RigidFormer authors say "Dense, sustained contact remains the most difficult regime." — [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)
- **SDF-Sim** (Rubanova et al.; arXiv 2405.14045; no venue listed). It replaces mesh-face collision detection with learned per-object SDFs, a local and implicit shape representation. It scales to "hundreds of objects and up to 1.1 million nodes," where mesh-based approaches run out of memory. The abstract gives no accuracy numbers. — [arXiv 2405.14045](https://arxiv.org/abs/2405.14045)
- **Rempe et al., "Predicting the Physical Dynamics of Unseen 3D Objects"** (WACV 2020; arXiv 2001.06291). It uses a global PointNet feature from 1024 surface points, extracted once and reused, with an LSTM over velocities, for single objects tossed or pushed on a plane.
  - Rollouts on unseen objects are "under 1 cm and 2.5 degrees." With whole categories left out, they are "less than 1.2 cm and 4 degrees."
  - Toppling (tilt > 45 deg) prediction reaches an average F-score of 0.64 on Boxes, Cylinders and Bottles. The paper has no no-shape ablation.
  - [ar5iv 2001.06291](https://ar5iv.labs.arxiv.org/html/2001.06291)
- **Local Neural Descriptor Fields** (Chun, Du, Simeonov, Lozano-Perez, Kaelbling; ICRA 2023; arXiv 2302.03573). Descriptors defined on local geometry let skills transfer to "unseen shape categories." The abstract gives no numbers. — [arXiv 2302.03573](https://arxiv.org/abs/2302.03573)
- **UOP-Net** (Noh et al.; arXiv 2303.08387; RA-L/IROS 2024 per search results). It is a DGCNN with EdgeConv local k-NN features, max-pooled to a global feature and decoded to per-point stable/unstable labels. On partial point clouds of unseen categories its success is 73.78%, versus 76.75% on seen categories, and versus 63.92% for the analytic convex-hull method (CHSA) with shape completion. — [ar5iv 2303.08387](https://ar5iv.labs.arxiv.org/html/2303.08387)

### Inferences
- The transformer can stay object-token (one token per object, as now). In both strong systems, though, contact is computed from local surface geometry relative to the other object or the floor, not from a global shape code: FIGNet uses closest-point face-face edges, RigidFormer uses per-point nearest-distance features before pooling. One max-pooled vector per object probably drops exactly what decides a topple: where the support edge is and how far the contact point sits from it.
- A practical middle path that matches RigidFormer: per-point features computed in the context of the neighbour (relative displacement to the nearest point of the other object or the ground), pooled to the object token, plus a few anchor or patch tokens per object.
- FIGNet beating baselines on MOVi-B after training on only 3 primitive shapes is the strongest evidence that local contact features close the gap from boxes and cylinders to scanned meshes. The current 0.44-vs-0.68 gap points to the encoder, not just to data.

### Gaps
- I found no paper comparing global versus local shape encoders specifically for topple or stability prediction among neighbouring objects.
- RigidFormer has no explicit global-versus-local ablation. Its point-count generalisation, anchor-count and positional-encoding ablation numbers were not in the parts I read.

---

## 2. Pretrained shape encoders vs end-to-end training

### Takeaway
For manipulation, the evidence mostly says simple end-to-end point encoders match or beat bigger pretrained backbones. Pretraining helps modestly on average, but not on every task. I found no clean frozen-versus-fine-tuned comparison for a dynamics or physics world model.

### Cited Findings
- **DP3** (3D Diffusion Policy; arXiv 2403.03954). Its lightweight encoder (3-layer MLP, max-pool, LayerNorm, 64-dimensional output) was compared with PointNet++, PointNeXt and Point Transformer, including pretrained PointNet++ and PointNeXt. None of the complex or pretrained encoders were competitive. Snippets show average success of roughly 1-2.3 for those rows, versus 78.3 for the DP3 encoder. A PointNet with T-Net and BatchNorm removed reaches 72.3. These figures come from search snippets; I could not open the PDF, which was too large. — [arXiv 2403.03954](https://arxiv.org/pdf/2403.03954)
- **Point Cloud Matters / OBSBench** (Zhu et al.; NeurIPS 2024 Datasets and Benchmarks; arXiv 2402.02500).
  - From-scratch PointNet reaches mean success 0.39 with ACT, versus 0.37 for SpUNet and 0.32 for RGB ResNet.
  - The pretrained point model PonderV2, trained on only 4.5K point clouds, reaches 0.43, versus 0.37 for from-scratch SpUNet.
  - "Using PVRs can lead to better performance on average, though not for all individual tasks."
  - Under ±5/10 deg camera shifts, from-scratch PointNet holds up best (0.40), ahead of pretrained PonderV2 (0.25).
  - Point clouds "do not demonstrate a significant advantage in sample efficiency."
  - [arXiv HTML 2402.02500v3](https://arxiv.org/html/2402.02500v3)
- Rempe et al. used PointNet pretrained on ModelNet40 and fine-tuned end-to-end in the dynamics model. They report no from-scratch comparison. — [ar5iv 2001.06291](https://ar5iv.labs.arxiv.org/html/2001.06291)
- SculptBot (arXiv 2309.08728; no venue listed) uses a "pre-trained point cloud reconstruction Transformer" as the state for a latent clay-dynamics model. The abstract has no from-scratch comparison. — [arXiv 2309.08728](https://arxiv.org/abs/2309.08728)
- Outside robotics, ExpPoint-MAE (arXiv 2306.10798) reports that a frozen Point-MAE backbone with only a classification head is "vastly inferior" to unfreezing it. This is a classification result, not dynamics. — [arXiv 2306.10798](https://arxiv.org/pdf/2306.10798)
- Physion (Bear et al.; arXiv 2106.08261) found that GNNs given ground-truth physical state "perform substantially better" than vision models. The authors conclude that extracting physical scene representations is the bottleneck. — [arXiv 2106.08261](https://arxiv.org/abs/2106.08261)

### Inferences
- Exact surface points from the simulator are a clean, complete input, which is the regime where small end-to-end encoders do well. Large pretrained models (Point-MAE, ULIP, Objaverse-scale) mainly help with noisy, partial or real perception, which is not the immediate need.
- If pretraining is tried, an autoencoder on the project's own object set (self-supervised on 128-point clouds, as in NDF-style occupancy pretraining) and then fine-tuning is the evidence-consistent variant. Keeping a pretrained encoder frozen has weak support.

### Gaps
- I found no study comparing frozen and fine-tuned pretrained shape encoders (Point-MAE, Point-BERT, ULIP, DeepSDF, occupancy) on a physics or dynamics prediction target.
- I did not verify the exact DP3 Table V numbers against the PDF.

---

## 3. Frames and equivariance

### Takeaway
The frame choice matters a lot for point-cloud learning: frames that align the data across time and across objects (end-effector or target-object frames) learn faster than world or base frames, and the best frame depends on the task. Equivariance improves data efficiency and gives a better result at every compute budget in a rigid-body interaction benchmark. However, enough rotation augmentation lets non-equivariant transformers close the data-efficiency gap.

### Cited Findings
- **Frame Mining** (Liu, Li, Ling, Li, Su; CoRL 2022; arXiv 2210.07442). The choice of point-cloud frame "strongly affects learning performance" across backbones. End-effector and target-part frames "achieve higher training efficiency" than world or robot-base frames, which the authors attribute to better alignment over time. The best frame varies by task, and fusing several frames matches or beats the best single frame on 5 tasks. — [arXiv 2210.07442](https://arxiv.org/abs/2210.07442)
- **"Does equivariance matter at scale?"** (Brehmer, Behrends, de Haan, Cohen; TMLR; arXiv 2410.23179). On rigid-body interaction prediction with transformers:
  - Equivariance improves data efficiency, but non-equivariant models with data augmentation close the gap "given sufficient epochs."
  - Equivariant models beat non-equivariant ones at every compute budget tested, and both follow power laws.
  - The abstract gives no numbers.
  - [arXiv 2410.23179](https://arxiv.org/abs/2410.23179)
- **Neural Descriptor Fields** (Simeonov, Du, et al.; arXiv 2112.05124; the arXiv page lists no venue, though the paper is widely cited as ICRA 2022). They are SE(3)-equivariant by construction, built on a Vector Neurons encoder pretrained by 3D occupancy auto-encoding. They learn from "few (5-10) demonstrations" and generalise across instances and 6-DoF poses. — [arXiv 2112.05124](https://arxiv.org/abs/2112.05124)
- **Vector Neurons** (Deng et al.; arXiv 2104.12229; the arXiv page lists no venue, though the paper is widely cited as ICCV 2021). It is an SO(3)-equivariant layer set (linear, nonlinearity, pooling, normalisation) that can be added to PointNet or DGCNN backbones, with accuracy "comparable" to specialised methods. The abstract gives no comparison against augmentation. — [arXiv 2104.12229](https://arxiv.org/abs/2104.12229)
- FIGNet contact features are relative vectors (closest-point displacement, normals), so they are translation-equivariant and independent of the world origin. — [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- RigidFormer computes features in the world frame, but per-point inputs are relative quantities (displacement to the nearest other object or ground, offset from the first frame). Positional encodings were ablated, though I did not see the numbers. — [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)

### Inferences
- Body-frame points are the right canonical shape description; they are rotation-invariant by construction. Contact-relevant quantities, though, are relational: neighbour points expressed in the moving object's frame, the hand's points in each neighbour's frame, and gravity direction in the body frame. These should be supplied explicitly or computed inside attention. Gravity direction in the body frame matters most for tilt, since a topple is a rotation relative to gravity.
- Gravity breaks full SO(3) symmetry. Full SE(3) equivariance is therefore overkill. Equivariance about the vertical axis (rotation in the table plane plus translation) is the relevant symmetry. Plain transformers with yaw and translation augmentation should reach most of the benefit, given Brehmer et al.'s finding that augmentation closes the data-efficiency gap.

### Gaps
- I found no numbers comparing sin/cos or NeRF-style positional encoding of contact geometry against raw coordinates in a rigid-body dynamics model.
- I found no study comparing object-frame and world-frame shape input specifically for topple prediction.

---

## 4. Point counts, sampling, normalisation, partial vs complete

### Takeaway
Max-pooled point encoders are robust to point count: PointNet loses only 2.4-3.8% accuracy with half the points removed, and performance saturates around 1K points for classification. Learned simulators use from about 50 to over a thousand surface points per object. RigidFormer generalises across point counts (trained on 128-1024 points). Partial clouds cost accuracy, and shape completion recovers most of it.

### Cited Findings
- **PointNet** (arXiv 1612.00593). It samples "1024 points on mesh faces according to face area" and normalises them "into a unit sphere."
  - With 50% of points missing, accuracy drops only 2.4% under furthest-point sampling and 3.8% under random sampling. VoxNet drops 40.3 points under the same test.
  - Performance saturates at about 1K points.
  - The output depends on at most K "critical points," where K is the max-pool width. Widening the max-pool from 64 to 1024 gains 2-4%.
  - [ar5iv 1612.00593](https://ar5iv.labs.arxiv.org/html/1612.00593)
- FIGNet MOVi-A uses 51 nodes for cubes and 64 for spheres and cylinders. MOVi-B shapes have "a few hundred up to just over one thousand vertices per object." — [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- RigidFormer was trained on 128-1024 points and tested at 768 to check point-count generalisation; I did not see the numbers. Its 4 anchors are chosen by farthest-point sampling. — [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)
- RigidFormer on partial depth point clouds, 100 frames, MOVi-B: 0.108 m / 12.65 deg with full clouds, 0.142 m / 14.29 deg with partial clouds, 0.136 with partial clouds and retraining, and 0.120 / 13.21 with partial clouds plus completion and retraining. On MOVi-Sphere, partial input more than doubles position error (0.078 to 0.184 m), and completion restores it to 0.083. — [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)
- UOP-Net samples 2048 random points per object with rotation, shear, jitter and noise augmentation. With full point clouds, the analytic convex-hull method CHSA wins (86.31% vs 82.79%). With partial clouds, UOP-Net wins (69.35% vs 49.43%). — [ar5iv 2303.08387](https://ar5iv.labs.arxiv.org/html/2303.08387)
- Rempe et al. use 1024 surface points, with objects normalised to fit a unit cube of about 0.5 m. — [ar5iv 2001.06291](https://ar5iv.labs.arxiv.org/html/2001.06291)
- In OBSBench, sampling after merging the point cloud and including colour with coordinates helped (PointNet with ACT went from 0.31 to 0.45). No point-count sweep was reported. — [arXiv HTML 2402.02500v3](https://arxiv.org/html/2402.02500v3)

### Inferences
- 128 points sits at the low end, but it is within the range used by learned simulators for simple-to-moderate shapes (51-64 nodes for FIGNet primitives). Plain random surface sampling at 128 points can under-sample a thin base rim or a narrow foot. That rim is what decides the support polygon, and so the topple. Farthest-point sampling, or area-weighted sampling plus FPS, gives more even coverage. Adding extra points on the convex-hull base region is worth testing.
- Normalisation: for physics, keep metric units (fixed metres, not per-object unit-sphere scaling). Topple thresholds depend on absolute COM height and base width relative to contact forces. If coordinates are scaled for conditioning, also feed the scale as a scalar. Classification-style unit-sphere normalisation (PointNet, Rempe) throws away absolute size.
- Points come straight from the simulator mesh, so they are complete. Partial-cloud handling matters only for later real-world deployment, where completion helps (RigidFormer).

### Gaps
- I found no sweep over points per object (e.g. 32/64/128/256) for dynamics or topple accuracy.
- I found no curvature-weighted versus uniform sampling comparison for dynamics.

---

## 5. Physical properties not visible in geometry (mass, centre of mass, friction)

### Takeaway
The standard practice in learned rigid simulators is to append mass, friction and restitution as per-node or per-point scalars. Dropping them costs about 8-31% position error but at most 7% orientation error in RigidFormer. Hidden properties can instead be inferred from interaction history: an LSTM inferred friction in Rempe et al., and AdaptiGraph does online inverse optimisation. Physion++ shows that standard models do not learn this inference unless it is designed in.

### Cited Findings
- FIGNet: "We append mass, friction and restitution to the features for each node of the object." MOVi-A/B materials are metal (friction 0.4, restitution 0.3, density 2.7) or rubber (friction 0.8, restitution 0.7, density 1.1). MOVi-C uses a uniform 0.5 / 0.5 / 1.0. — [ar5iv 2212.03574](https://ar5iv.labs.arxiv.org/html/2212.03574)
- RigidFormer's per-point inputs include mass, friction and restitution. Removing them (MOVi-B, 100 frames) changes error from 0.108 m / 12.65 deg to 0.129 m / 13.14 deg. That is 8-25% higher position error at step size 1 and 8-31% at larger steps, but at most 7% higher orientation error. The authors conclude the parameters are used "mainly to place objects." COM is not a separate input. — [arXiv HTML 2605.09196](https://arxiv.org/html/2605.09196)
- Rempe et al. assume uniform density with constant friction and density, and mass and COM are not inputs. When friction varies between 0.35 and 0.65, giving the model 6 observed velocity steps recovers constant-friction accuracy (0.358 vs 0.369 cm). The authors attribute this to the LSTM's hidden state implicitly inferring friction. — [ar5iv 2001.06291](https://ar5iv.labs.arxiv.org/html/2001.06291)
- **AdaptiGraph** (RSS 2024; arXiv 2407.07889). A graph-based dynamics model is conditioned on a physical-property variable; for rigid boxes this is the centre-of-pressure position. At deployment the variable is estimated by inverse optimisation, minimising Chamfer distance between predicted and observed graph states. — [arXiv 2407.07889](https://arxiv.org/abs/2407.07889), [project page](https://robopil.github.io/adaptigraph)
- **Physion++** (Tung et al.; NeurIPS 2023 Datasets and Benchmarks; arXiv 2306.15668). "Models trained with standard methods and datasets do not spontaneously learn to infer latent properties." Models that encode objectness and physical states predict better, but all stay far below humans. — [arXiv 2306.15668](https://arxiv.org/abs/2306.15668)
- UOP-Net does not model mass or COM explicitly. It notes that analytic methods depend on COM, and that a partial-cloud convex hull "lacks information about the hidden part," which makes COM hard to determine. — [ar5iv 2303.08387](https://ar5iv.labs.arxiv.org/html/2303.08387)

### Inferences
- For topples, COM location relative to the support polygon is the decisive hidden quantity. 128 surface points alone do not give the volumetric centroid; the network would have to learn to integrate the enclosed volume. Two cheap fixes make this explicit while keeping geometry primary: put the body-frame origin at the COM, so points are expressed relative to it, and keep mass, friction and COM-offset scalars (if density is non-uniform) as per-object features. Dropping the existing scalars when moving to points loses information the box summary carried and gains nothing.
- RigidFormer's finding that physics parameters matter for position but barely for orientation suggests geometry carries most of the rotation (topple) signal for uniform-density objects. This is weak, indirect evidence from MOVi, not a topple metric.
- If the box summary over-reports mesh stability, a likely mechanism (unverified) is that half-extents give an axis-aligned bounding box. For tapered, rounded or footed scanned meshes, that box's bottom face is wider than the true contact footprint, and its centre may differ from the true COM. A box model therefore "sees" a wider base and lower tipping risk than the real mesh. This fits the reported bias toward over-stability.

### Gaps
- I found no ablation that removes COM specifically (as opposed to mass, friction and restitution together) from a learned rigid simulator.
- I found no paper reporting topple or stability accuracy from geometry alone versus geometry plus scalars for uniform-density objects.

---

## 6. Stability / toppling prediction from shape

### Takeaway
Learned stability prediction from point clouds works on unseen objects. UOP-Net reaches 74% success on unseen categories from partial clouds and about 85% in real-world trials, and an earlier approach reached 83% stability accuracy. Analytic convex-hull and COM methods win when the full shape is known. With complete simulator geometry, a physics-informed geometric feature (support polygon and COM projection) is a strong prior that learned encoders often fail to beat.

### Cited Findings
- **UOP-Net** (arXiv 2303.08387). UOP-Sim has 17,408 objects and 69,027 stable-plane annotations. Labels come from 512 drop orientations per object in simulation, with pose clustering and a 10-deg table-tilt re-check.
  - Partial clouds: 7.73 deg / 0.74 cm error and 69.35% success, versus 23.69 deg and 65.07% for RPF and 49.43% for CHSA.
  - Unseen categories: 73.78%.
  - Real YCB objects: 8.5 of 10 average successes.
  - Full clouds: analytic CHSA is best (86.31%).
  - [ar5iv 2303.08387](https://ar5iv.labs.arxiv.org/html/2303.08387)
- A 2025 follow-up (arXiv 2510.14584) notes that UOP-Net assumes planar supports, omits edge-proximal placements, and is beaten on geometrically complex objects by a model-free placeability metric. — [arXiv 2510.14584](https://arxiv.org/pdf/2510.14584)
- **Jiang, Saxena et al.** (Stanford, "Learning to place new objects"). Learned placement stability from point clouds with an average 83% stability accuracy and 82% for choosing a correct placing area. The venue was not checked; this is the Stanford PDF from search results. — [Stanford PDF](https://ai.stanford.edu/~asaxena/papers/learning_to_place_new_objects.pdf)
- **ShapeStacks** (Groth, Fuchs, Posner, Vedaldi; ECCV 2018; arXiv 1804.08018). Image-based stability classifiers were trained on 20,000 simulated primitive stacks. They transfer to real block towers, with state-of-the-art results on a public benchmark, and generalise to taller stacks and counterbalanced structures. The input is images, not point clouds, and the abstract gives no numbers. — [arXiv 1804.08018](https://arxiv.org/abs/1804.08018)
- Rempe et al. predict toppling (tilt > 45 deg) per step from a global PointNet feature, with an F-score of 0.64 on Boxes, Cylinders and Bottles, where about half the trajectories topple. — [ar5iv 2001.06291](https://ar5iv.labs.arxiv.org/html/2001.06291)
- Analytic baseline in practice: trimesh / scene_synthesizer `compute_stable_poses` assumes uniform density and a watertight mesh unless a COM is supplied. It scores convex-hull faces by landing probability and builds a graph of which faces topple onto which, and it can perturb COM with Gaussian noise. — [scene_synthesizer docs](https://scene-synthesizer.github.io/python_api/scene_synthesizer.assets.compute_stable_poses.html)

### Inferences
- Static stability depends on the convex hull of the contact footprint and the COM height and projection. Feeding cheap geometric descriptors derived from the 128 points could give the model the topple-relevant structure directly while the encoder learns the rest: convex-hull base footprint, COM height, minimum tipping angle about the support edges. This mirrors CHSA beating learned models when shape is complete. The descriptors are task-agnostic and computed from the object's own geometry, so they do not violate the task-agnostic constraint.
- A useful offline check before training: per-object static tipping angle computed from mesh and COM, compared between the box summary and the true mesh. If the box overestimates the tipping angle mainly for scanned meshes, that pinpoints why the current model under-predicts mesh topples.

### Gaps
- I found no "will it fall" benchmark built on point clouds for multi-object contact while a hand moves among neighbours. Physion and Physion++ are video-based. ShapeStacks is image-based with primitives.
- I found no learned-versus-analytic comparison of dynamic topple risk (as opposed to static resting stability) from point clouds.
