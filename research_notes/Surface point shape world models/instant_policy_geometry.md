# Instant Policy and Johns-lab geometry representations (point-cloud encoding lessons for an object-token world model)

Scope and verification. The research session was on 2026-12-03. I read these sources in full text:
- Instant Policy (IP): arXiv 2411.12633, v1 (19 Nov 2024) and v2 (25 Apr 2025), via arXiv HTML. v1 and v2 differ only in the experimental-setup paragraph. v2 adds "roughly equivalent to using 700K unique trajectories" and "we randomise the number of demos in context between 1 and 5". Every geometry detail below is identical in both versions.
- The ICLR 2025 OpenReview reviews and meta-review. These came through the OpenReview search API, because the forum page asks for a challenge.
- The public GitHub repos `vv19/instant_policy` and `vv19/iga`, cloned and inspected.
- The arXiv HTML of IGA (2310.12238), MT3 (2511.10110), SynthICL (2606.08154), Instant-Fold (2606.04269) and ZeroBot (2609.34010).
- The Machenta blog.

Tags:
- **[S]** = read in the source.
- **[Code]** = read in released code. For the compiled IP module this means only the symbol names visible with `strings`.
- **[Inf]** = my inference.

I re-checked the earlier internal report (`reports/In context world model adaptation.md`, Instant Policy section) against the source. It is correct on M=16 scene nodes, 6 gripper keypoints, the frozen occupancy encoder, sin/cos edges, the σ/φ/ψ split, 2 denoising steps, 2 ShapeNet objects with 2-6 waypoints, ~700K trajectories over 5 days on one 3080-Ti, 0.97/0.82/0.71, 88.75% and 40→90%. Two small corrections:
- Training uses N−1 pseudo-demos as context (randomised 1-5), not exactly one.
- The occupancy target is *surface* occupancy (is the query on the surface?), not inside/outside.

## Q1. How IP turns a point cloud into scene nodes, and the geometry encoder

### Takeaway
IP partitions the segmented, end-effector-frame point cloud (2048 points) into **M = 16 local patches** using farthest point sampling. Each patch becomes one node: the centroid position plus a 512-d feature from a small PointNet++-style Set-Abstraction encoder. Relative point offsets are fed through NeRF sin/cos encodings with 10 octaves. The encoder is pretrained separately as a *local* implicit occupancy (surface) autoencoder on ShapeNet and **kept frozen**. Training it end-to-end "did not work at all", and fine-tuning it was "significantly worse".

### Cited Findings
- **Sampling and encoder** [S]: "we sample M points from a dense point cloud P^t using the Furthest Point Sampling Algorithm and encode local geometry around them with Set Abstraction (SA) layers (Qi et al., 2017), obtaining feature vectors F and positions p … The separately pre-trained φ, an implicit occupancy network (Mescheder et al., 2019), ensures these features describe local geometries" — [IP §3.2](https://arxiv.org/html/2411.12633v2)
- **Node count and input** [S]: "We downsample the point clouds to contain 2048 points and express them in the end-effector frame as T_EW × P to achieve stronger spatial generalisation capabilities … producing M=16 nodes." The point clouds are segmented "objects of interest" only. They include no robot, table or distractor points — [IP App. E](https://arxiv.org/html/2411.12633v2)
- **Encoder architecture** [S]: "We parameterise φ_e as a network composed of 2 Set Abstraction layers … enhanced with Nerf-like sine/cosine embeddings. It samples M centroids from the dense point cloud and embeds the local geometries around them into feature vectors of size 512." Point positions relative to the centroid are not fed raw as p_j − p_i ∈ R³. They are encoded as (sin(2^0 π(p_j−p_i)), cos(…), …, sin(2^9 π(p_j−p_i)), cos(2^9 π(p_j−p_i))), "enabling the model to capture high-frequency changes in the position of the dense points and capture the local geometry more precisely." — [IP App. A](https://arxiv.org/html/2411.12633v2)
- **Decoder and pretraining objective** [S]: The decoder ψ_e is "an eight-layer MLP with residual connections, that uses the same Nerf-like embeddings to represent the position of the query point". The task is "given this embedding and a query point … determine whether the query lays on the surface of the object: ψ_e(φ_e(P),q) → [0,1]". "Each local embedding is used to reconstruct only a part of the object, reducing the complexity of the problem and allowing it to generalise more easily." Training data comes from ShapeNet. "For training Instant Policy, we do not use the decoder and keep the encoder frozen." — [IP App. A](https://arxiv.org/html/2411.12633v2)
- **No input normalisation** [S]: "We do not normalise the position of the point cloud observations but rather rely on the sine/cosine embeddings, a strategy that we found to be sufficient." — [IP App. E](https://arxiv.org/html/2411.12633v2)
- **Re-encoding at imagined poses** [S]: For action nodes, the point cloud is transformed by T_EA⁻¹ and **re-encoded**. "As there are no absolute positions in the graph, this is equivalent to applying the actions to the gripper pose … but it allows us to recompute the geometry embeddings of the point clouds at their new pose, better matching the ones from the demonstrations." — [IP App. E](https://arxiv.org/html/2411.12633v2)
- **Frozen vs trained, and encoder size** [S]: "Training from scratch did not work at all, while fine-tuning resulted in significantly worse performance. We also experimented with larger sizes of the encoder and saw no improvement, indicating that the geometry information was already well represented." (Qualitative only; no numbers are given.) — [IP App. H](https://arxiv.org/html/2411.12633v2)
- **Released code: compiled encoder** [Code]: The IP repo releases only inference code. The model is a compiled Cython `instant_policy.so` with a 12-line `.pyi` stub (`GraphDiffusion`, `sample_to_cond_demo`). Its symbol table includes `SceneEncoder`, `scene_encoder_path`, `./checkpoints/scene_encoder.pt`, `SAModule`, `PointNetConvPE`, `PositionalEncoder`, `fps`, `nearest`, `ratio`, `local_num_freq`, `local_nn_dim`, `freeze_encoder`, `pre_trained_encoder`, `num_scenes_nodes`. No `knn`/`radius` or Vector-Neuron symbols appear. — [github.com/vv19/instant_policy](https://github.com/vv19/instant_policy)
- **Released code: preprocessing** [Code]: Point-cloud preprocessing in `utils.py` is a 1 cm voxel downsample (`voxel_size=0.01`), Open3D statistical outlier removal (20 neighbours, std ratio 2.0), then random sampling to 2048 points, transformed into the EE frame. — [vv19/instant_policy utils.py](https://github.com/vv19/instant_policy)
- **Precursor encoder (IGA, CoRL 2023), with readable source** [S][Code]: The same recipe with **K = 8** centroids per object. The steps: FPS centres; "we group all the points in the original point cloud according to their closest centroid and re-centre them around their respective centroids"; a shared PointNet (eight-layer MLP with skip connections) with **Vector Neurons** for SO(3)-equivariant features (~1.7M parameters); occupancy decoder with L = 10 frequencies; 100,000 ShapeNet samples labelled with PySDF; two RTX 2080Ti — [IGA arXiv HTML](https://arxiv.org/html/2310.12238). In code, `create_clustered_data_sample` uses `fps(pcd, ratio=num_clusters/N)` then `nearest(pcd, centres)`, i.e. a Voronoi partition, not ball query. The occupancy label is `|SDF| < 0.002` m → 1, i.e. the query lies within 2 mm of the surface. The config has `local_num_freq: 10`, `local_nn_dims: [None, 512, 512, 512, 768]` and 500k steps — [vv19/iga reconstruction_dataset.py, configs/reconstruction.py](https://github.com/vv19/iga)

### Inferences
- [Inf] IP's grouping is very likely IGA's FPS-plus-nearest-centroid (Voronoi) partition rather than PointNet++ ball query. Three clues: the `fps`/`nearest`/`ratio` symbols, no `knn`/`radius` symbols, and the identical occupancy recipe. So each of the 16 patches is roughly 1/16 of the visible surface, and patch size scales with object size.
- [Inf] Unlike IGA, IP's paper never claims equivariance, and no VN symbols appear in the compiled module. Patch features are therefore translation-invariant (points are centred on the centroid) but **not rotation-invariant**. This would explain why IP re-encodes the point cloud at each imagined action pose rather than rotating features.
- [Inf] The 10-octave encoding (2^0 π to 2^9 π) is applied to metre-scale offsets with no normalisation. That spans wavelengths of 2 m down to about 3.9 mm, so the encoder is built to resolve millimetre-scale local shape. This matches the IGA label band (2 mm surface shell).
- [Inf] For our world model, IP's evidence (frozen, geometry-only pretraining beats end-to-end) fits a regime where the downstream loss (action denoising) gives a weak, indirect signal about shape. In a dynamics model, the topple label is also rare and indirect. That argues for pretraining a local-patch encoder on a dense geometric self-supervised target, rather than hoping a sparse dynamics loss teaches geometry. But IP gives no evidence about whether a frozen geometry-only feature carries what dynamics needs (e.g. support polygon, centre of mass (COM) relative to edges). The encoder was never tested on physics.

### Gaps
- The edge-encoding frequency count D is not given for the graph edges (only for the encoder, 10 octaves). Not stated in the paper; the code is compiled.
- No quantitative numbers exist for frozen vs fine-tuned vs from-scratch encoders, encoder size, or M (number of scene nodes). App. H is qualitative only, and M = 16 is never ablated.
- The SA layer radii, neighbourhood sizes and MLP widths of the IP encoder (as distinct from IGA's) are not in the paper and are hidden in the `.so` file and the Google-Drive weights (`scene_encoder.pt`). I did not download the weights.
- The size of IP's occupancy pretraining dataset is not stated for IP (IGA used 100k ShapeNet samples).

## Q2. Graph structure: nodes, edges, edge features, frame, heterogeneous transformer

### Takeaway
IP's graph is heterogeneous and entirely relative:
- **Nodes.** 16 scene nodes per timestep plus 6 gripper-keypoint nodes per timestep.
- **Edges.** Scene↔gripper edges within each local graph; gripper↔gripper edges across demo time; edges from every demo gripper node to the current gripper nodes; current→action gripper edges.
- **Edge features.** Multi-octave sin/cos of the relative 3D position p_j − p_i.

Three separate 2-layer heterogeneous graph transformers (hidden 1024, 16 heads) run in sequence: σ for local graphs, φ for context into current gripper nodes, ψ for action nodes. Separate weights per node and edge type mattered: homogeneous graphs and a fully connected graph were much worse.

### Cited Findings
- **Gripper nodes** [S]: 6 keypoints on the end-effector, rigidly transformed (p_g = T_WE × p_kp), with features F_g = [f_g^i, φ_g(s_g)], i.e. a learned node-identity embedding plus a gripper-state embedding — [IP §3.2](https://arxiv.org/html/2411.12633v2)
- **Edges and their encoding** [S]: "we link scene and gripper nodes with directional edges and assign edge attributes e representing relative positions in Cartesian space. To increase the precision and capture high-frequency changes in the positions … e_ij = (sin(2^0 π(p_j−p_i)), cos(2^0 π(p_j−p_i)), …, sin(2^{D−1} π(p_j−p_i)), cos(2^{D−1} π(p_j−p_i)))", following Zhou et al. (2023) — [IP §3.2](https://arxiv.org/html/2411.12633v2)
- **Context edges** [S]: Gripper nodes are linked across time ("red edges"), and all demo gripper nodes connect to the current gripper nodes ("grey edges"), so the edge count grows linearly with N and L — [IP §3.2](https://arxiv.org/html/2411.12633v2)
- **Action nodes** [S]: Actions are local graphs "as if the actions were executed and the gripper moved", which "allows 'imagining' spatial implications of actions". Edges between current and future gripper nodes carry the relative movement — [IP §3.2](https://arxiv.org/html/2411.12633v2)
- **Attention form** [S]: The transformer follows Shi et al. (2020), with F_i' = W1 F_i + Σ_j att_ij (W2 F_j + W5 e_ij) and att_ij = softmax((W3 F_i)ᵀ(W4 F_j + W5 e_ij)/√d). The edge feature enters both the key and the value — [IP Eq. 3](https://arxiv.org/html/2411.12633v2)
- **Network sizes** [S]: Three networks σ, φ, ψ, each "a heterogeneous graph transformer … with 2 layers and a hidden dimension of size 1024 (16 heads, each with 64 dimensions)". "Each node and edge type are processed with separate learnable weights and aggregated via summation", with layer norm and residuals; the output is a 2-layer GeLU MLP per action node — [IP App. C](https://arxiv.org/html/2411.12633v2)
- **Bottleneck** [S]: The current gripper nodes after φ form "a clear and meaningful bottleneck"; IP uses it for the language modality transfer — [IP App. C, J](https://arxiv.org/html/2411.12633v2)
- **Frame** [S]: Point clouds are expressed in the EE frame. "There are no absolute positions in the graph." — [IP App. E](https://arxiv.org/html/2411.12633v2)
- **Model sizes** [S]: The model is 117M parameters in the main runs. Scaling from 69M to 117M "increases significantly" the plateau success, and 178M gives "only minor, insignificant improvements" — [IP §4.2](https://arxiv.org/html/2411.12633v2)
- **Edge-type names** [Code]: Compiled symbols include `s_rel_s_mask`, `s_rel_g_mask`, `g_rel_g_mask`, `s_rel_s_mask_demo`, `s_rel_g_action_mask`, `rel_demo`, `rel_action`, `rel_cond`, `add_rel_edge_attr` and `create_dense_edge_idx` — [vv19/instant_policy .so](https://github.com/vv19/instant_policy)

### Inferences
- [Inf] The `s_rel_s` mask names suggest scene-to-scene edges also exist within a local graph. The paper text and Fig. 2 describe only scene↔gripper edges explicitly, so this is unconfirmed.
- [Inf] For an object-token world model, the transferable pattern is threefold: (i) many patch-nodes per object instead of one token; (ii) relative-position sin/cos edge features fed into attention keys *and* values; (iii) per-type weights (e.g. same-object patch↔patch vs other-object patch↔patch vs hand↔patch edges). In IP, "dense self-attention" with no explicit relational structure failed even on simple tasks. That is the closest available evidence on "flat tokens vs relational graph" for point-patch inputs.

### Gaps
- The value of D (edge octaves) and the gripper keypoint locations are not given in the paper.
- There is no ablation of the edge positional encoding (e.g. raw xyz vs sin/cos, or the number of octaves) in the paper or appendix.

## Q3. Ablations: what worked and what did not (with numbers)

### Takeaway
The only quantitative ablations in IP are Table 2, all on 24 unseen RLBench tasks as Δ% versus the base model. They cover action parameterisation, diffusion mode, horizon, diffusion steps, demo length and number of demos. **No ablation of the geometry representation is quantitative.** Encoder freezing, homogeneous vs heterogeneous graphs, fully connected graphs, one big network and the number of gripper nodes are reported qualitatively in App. H. The novel-geometry experiment shows that more diverse context demos (1→4) raise success from 40% to 90%.

### Cited Findings
- **Table 2, design choices (Δ% success)** [S] — [IP Table 2](https://arxiv.org/html/2411.12633v2):
  - Action mode: Δp (no decoupling) −15; decoupled (Δp_t, Δp_r) 0 (base); (Δt, Δq) quaternion −37; (Δt, Δθ) angle-axis −21.
  - Diffusion mode: flow 0 (base); sample −6; noise −7; no diffusion (direct regression) −29.
  - Prediction horizon T: 1 → −52; 4 → −13; 8 → 0 (base); 16 → −4.
- **Table 2, inference parameters (Δ%)** [S] — [IP Table 2](https://arxiv.org/html/2411.12633v2):
  - Diffusion steps K: 1 → −16; 2 → −2; 4 → 0; 8 → 0.
  - Demo length L: 1 → −71; 5 → −26; 10 → 0; 15 → +1.
  - Number of demos N: 1 → −12; 2 → 0; 3 → +2; 4 → −1.
- **Main RLBench results** [S]: 24 tasks, 100 rollouts each. IP scores 0.97 (seen, PD++), 0.82 (unseen, PD++) and 0.71 (PD only), versus BC-Z* 0.59/0.43/0.36, Vid2Robot* 0.60/0.37/0.38 and GPT2* 0.65/0.31/0.34. The baselines use "the same pre-trained encoder" and roughly the same parameter count. PD++ means fine-tuning for 100K steps on a 50/50 mix of pseudo-demos and 20 demos for each of 12 RLBench tasks — [IP §4.1, Table 1](https://arxiv.org/html/2411.12633v2)
- **Real-world results** [S]: 16 tasks, 10 rollouts each. IP averages 88.75%, versus 34.38% (BC-Z*), 40.63% (Vid2Robot*) and 36.88% (GPT2*). Before these runs the model was co-fine-tuned on 5 demos from each of 5 other tasks "to help the model handle imperfect segmentations and noisy point clouds" — [IP §4.3, Table 3](https://arxiv.org/html/2411.12633v2)
- **Novel geometry (Table 4)** [S]: Context demos used different objects of the same category, and testing used unseen objects. Average success by N = 1/2/3/4 demos was 40/52.5/85/90%. Open box: 2, 5, 10, 10 of 10. Fold in half: 7, 8, 10, 10. Mug on plate: 7, 8, 9, 9. Unplug charger: 0, 0, 5, 7. This is described as "emergent", since training never mixed geometries across the context — [IP §4.3, Table 4](https://arxiv.org/html/2411.12633v2)
- **App. H, qualitative "did not work"** [S]: fully connected graph ("failed to produce good results, even for simple tasks"); one big network instead of σ/φ/ψ ("significant drop"); more gripper nodes ("minimal change", much more compute); no pretrained or fine-tuned encoder (above); homogeneous graph with type embeddings ("significantly worse … given the same number of trainable parameters"); predicting sparse waypoints instead of small actions (imprecise); larger learning rates than 1e-5 (unstable) — [IP App. H](https://arxiv.org/html/2411.12633v2)
- **Normalisation** [S]: Actions are capped at 1 cm and 3° per step and normalised to [−1, 1], which they "found to be crucial". Without the 10% gripper-state flip augmentation, "the policy would never try to re-grasp" — [IP App. D, E](https://arxiv.org/html/2411.12633v2)
- **Pseudo-data** [S]: PD only reaches 0.71 on RLBench. Training uses 2.5M steps (~700K unique trajectories, continuously generated), AdamW at lr 1e-5, ~5 days on one RTX 3080-Ti. Validation loss scales with steps and size — [IP §4, App. E, Fig. 6](https://arxiv.org/html/2411.12633v2)
- **Reviewer critique** [S]: A reviewer noted that the paper "does not investigate which of these components of graph diffusion or local graph structure is more important". All four reviews were rated 8; the paper was accepted as an ICLR 2025 Oral — [OpenReview je3GZissZc](https://openreview.net/forum?id=je3GZissZc)

### Inferences
- [Inf] The largest effects in Table 2 are representation choices on the *output* side (−37 for quaternions vs decoupled Cartesian keypoint flow). Representing rigid motion as displacements of several keypoints, then recovering SE(3) by SVD (Arun et al.), beat quaternion and angle-axis outputs by 21-37 points. That transfers directly to a world model predicting object pose 0.1 s ahead: predict per-point (or per-keypoint) displacements of each object's surface points and recover the rigid transform by SVD, rather than regressing quaternion or Euler deltas.
- [Inf] Geometry-specific ablations are the main hole. IP gives no evidence on M (16 vs other counts), on patch features vs raw xyz, or on frozen pretrained vs end-to-end features in numbers. Any claim that "IP shows 16 patches is enough" is unsupported.

### Gaps
- IP has no ablation of the number of scene nodes, of the positional-encoding choice, of a PointNet or no-geometry baseline, or of pseudo-data volume vs success. The paper does not report them.

## Q4. Stated limitations and failure modes (geometry, collision, precision)

### Takeaway
IP has no physics in training. Pseudo-demos are kinematic, "not … dynamically or even kinematically feasible", with no collision avoidance. The authors list as limitations: no collision avoidance, a lack of precision for "extremely low tolerances or rich contact dynamics", a Markov (no-history) assumption, and segmentation dependence. Observed failures include slips, objects flying off on contact in simulation, hitting the lamp, stalling and oscillation, and mimicking demo motion without achieving the goal on novel geometry.

### Cited Findings
- **Limitations** [S]: (1) needs segmented point clouds; (2) no colour or semantics; (3) short-horizon, Markovian; (4) sensitive to demo quality and downsampling; (5) "does not address collision avoidance or provide end-to-end control of the full configuration space"; (6) "lacks the precision needed for tasks with extremely low tolerances or rich contact dynamics". Suggested fixes: pseudo-demos that account for collisions, plus "additional features from vision models, force information, or past observations" — [IP §5](https://arxiv.org/html/2411.12633v2)
- **Kinematic data** [S]: "we do not need to ensure that these trajectories are dynamically or even kinematically feasible". Grasps are "mimicked" by attaching the nearest object to the gripper. Objects are 2 ShapeNet meshes on a plane, rendered with PyRender from 3 simulated depth cameras, with 1 cm / 3° waypoint spacing — [IP §3.4, App. D](https://arxiv.org/html/2411.12633v2)
- **Simulation failures** [S]: On Open Microwave and Put Umbrella, "the handle of the microwave would slip from the gripper, or the umbrella would fly off when in contact with the robot". "Our generated pseudo-demonstrations do not include any collision avoidance … the robot occasionally collides with the lamp by moving in a straight line". Stalling and oscillation are attributed to conflicting demos and the Markov assumption — [IP App. G](https://arxiv.org/html/2411.12633v2)
- **Real-world failures** [S]: The main failure was segmentation failure under occlusion. Segments that included robot or table points produced irrelevant nodes and actions — [IP App. G](https://arxiv.org/html/2411.12633v2)
- **Novel geometry failures** [S]: "policy sometimes just mimicked the motion observed during the demonstrations without achieving the desired outcome". Mug-on-plate succeeded "mainly due to the high tolerance of the task rather than true generalisation" — [IP App. G](https://arxiv.org/html/2411.12633v2)
- **Language modality failures** [S]: The right motions sometimes happened "at incorrect locations relative to the objects", which "likely stems from object features containing only geometric information without any semantic context" — [IP App. G](https://arxiv.org/html/2411.12633v2)
- **README guidance** [Code]: "when an object is grasped, there needs to be at least one more object in the observation to ground the motion" (a consequence of the EE frame) — [vv19/instant_policy README](https://github.com/vv19/instant_policy)
- **Reviewer on collisions and clutter** [S]: The pseudo-data "does not show how to avoid other obstacles … the Instant Policy method seems limited to tabletop manipulation where the scene is fully observable". Clutter and occlusion are a hindrance because "Instant Policy relies on all the objects in the scene being represented via nodes" — [OpenReview review](https://openreview.net/forum?id=je3GZissZc)

### Inferences
- [Inf] IP's geometry representation is used only for *where to move the gripper*, never to predict how objects respond to contact. Its failure list is exactly the contact and precision regime where neighbour topples happen. So IP is evidence for the *encoding* (local patch features plus relative edges), not for physics prediction from such features.
- [Inf] The EE-frame choice is a policy convenience that breaks when the reference moves with the gripper. For a world model of several objects that must predict neighbour motion, an EE-centric frame is the wrong default. Per-edge relative positions (pairwise offsets between patches of different objects and the hand) keep IP's translation invariance without tying everything to the gripper.

### Gaps
- No per-failure-type rates are reported; the failure discussion is qualitative.

## Q5. Later Johns-lab work (2024-2026) and Machenta: how the geometry representation changed; any dynamics prediction

### Takeaway
After IP the lab moved **away from point-cloud geometry encoders toward frozen 2D foundation features**:
- SynthICL (Jun 2026) uses RGB-only multi-view images with frozen DINOv3 and explicitly cites point-cloud sim-to-real noise.
- Instant-Fold (Jun 2026) uses FPS-sampled 3D surface points carrying DINOv3 features. It pretrains them with a contrastive loss supervised by simulator particle correspondences.
- MT3 (Science Robotics, Nov 2025) keeps segmented point clouds, with a PointNet++ occupancy-grid encoder for retrieval and analytic pose estimation for alignment.
- Machenta's VDA model (Oct 2026) is image-based and trained only in simulation; it publishes no architecture.

**No Johns-lab or Machenta paper predicts physical dynamics or contact outcomes.** ZeroBot (Sep 2026) uses a real simulator with generated meshes for RL, not a learned dynamics model.

### Cited Findings
- **Lab arXiv listing** [S]: from arXiv API queries for au:Johns_Edward and au:Vosylius (sorted by date):
  - ZeroBot 2609.34010 and Test-Time Spatial Reasoning 2609.33982 (both Sep 2026, Kapelyukh et al.)
  - SynthICL 2606.08154 and Instant-Fold 2606.04269 (Jun 2026)
  - Observer-Actor 2511.18140
  - MT3 2511.10110
  - Neural Stochastic Flows 2510.25769
  - OP-Gen 2509.06191
  - One-Shot Dual-Arm 2503.06831

  Vosylius' only post-IP arXiv paper is MT3 (co-author). I found no "Instant Policy 2" — [arXiv API Johns](https://export.arxiv.org/api/query?search_query=au:Johns_Edward&max_results=40&sortBy=submittedDate&sortOrder=descending); [arXiv API Vosylius](https://export.arxiv.org/api/query?search_query=au:Vosylius&max_results=20&sortBy=submittedDate&sortOrder=descending)
- **SynthICL (2606.08154; Qian, Fan, Ren, Wang, Johns)** [S]:
  - Point clouds "suffer from a substantial sim-to-real gap … noisy, incomplete, and dependent on accurate depth sensing and camera calibration … it requires real-world co-training". Pure point clouds discard RGB, so they are "less effective in tasks where objects have similar geometry but differ in appearances" — [SynthICL §1](https://arxiv.org/html/2606.08154)
  - Uses a frozen DINOv3 on segmented multi-view RGB, a cross-attention transformer, a flow-matching action head and an auxiliary subgoal-image prediction head. Training data is 3M Isaac Sim trajectories following IP's pseudo-demo recipe, "but without physics simulation" — [SynthICL §3](https://arxiv.org/html/2606.08154)
  - In simulation (12 RLBench tasks, one demo): average 75.0% (full), 72.2% without subgoal prediction, IP 72.4%, ICRT 60.1%. The IP numbers are taken from the IP paper's PD-only variant — [SynthICL Table 1](https://arxiv.org/html/2606.08154)
  - Real world (16 tasks, 20 rollouts each): 79.1%, versus IP (released checkpoint) 72.5% and ICRT 45.0%. IP lost most on look-alike objects, e.g. Stack Bowls 9/20 vs 20/20 — [SynthICL Table 2](https://arxiv.org/html/2606.08154)
  - Limitations: struggles on "tight insertion … complex physical contacts". Because pseudo-demos "do not explicitly model physical contacts or collision-free path planning", it collides near obstacles — [SynthICL §5](https://arxiv.org/html/2606.08154)
- **Instant-Fold (2606.04269; Wang, Qian, Johns)** [S]:
  - "Geometry-first representation": back-project masked RGB-D, then "use Farthest Point Sampling (FPS) to select N points that cover the garment surface". DINOv3 features are bilinearly sampled at each point's pixel, so "each cloth token consists of a 3D position together with its associated semantic feature" — [Instant-Fold §3](https://arxiv.org/html/2606.04269)
  - Attention uses RoPE-based 3D relative attention in a shared camera frame — [Instant-Fold §3.2](https://arxiv.org/html/2606.04269)
  - Temporal Contrastive Pretraining: "we use particle geometry to define correspondence targets for visual tokens … keep tokens corresponding to the same physical cloth location close in feature space under non-rigid deformation across time". This is applied via LoRA on DINOv3-ViT-S/16+ — [Instant-Fold §3.1, §4.1](https://arxiv.org/html/2606.04269)
  - Limitations: "robot kinematics and gripper–cloth contact are not modeled during data generation" — [Instant-Fold §5](https://arxiv.org/html/2606.04269)
- **MT3 / Learning a Thousand Tasks in a Day (2511.10110; Dreczkowski, Vitiello, Vosylius, Johns; Science Robotics, 12 Nov 2025, DOI 10.1126/scirobotics.adv7594)** [S]:
  - Input is a segmented target-object point cloud plus a language description.
  - Retrieval uses "a PointNet++ based encoder trained to predict occupancy grids using the dataset from [Vitiello et al., CoRL 2023]", picking the demo by cosine similarity.
  - Alignment uses Trajectory Transfer, i.e. relative-pose estimation, then motion planning; interaction replays the demo.
  - The BC baseline is a PointNet++ with CLIP-FiLM — [MT3 Methods](https://arxiv.org/html/2511.10110)
- **IGA (2310.12238, CoRL 2023)** [S]: IP's direct geometric precursor (see Q1). Its graph spans two objects' patch nodes with relative-position edges, scored by an energy-based model over SE(3) alignments. The SE(3)-equivariant features allow negatives to be made by transforming node positions and features. Limitation: it assumes "objects remain rigid" — [IGA](https://arxiv.org/html/2310.12238)
- **ZeroBot (2609.34010)** [S]: Generative real2sim meshes plus massively parallel RL in a physics simulator. Surface points are sampled on the generated mesh to propose contact poses, checked with cuRobo collision checking. It uses a simulator, not a learned dynamics model — [ZeroBot](https://arxiv.org/html/2609.34010)
- **Machenta (company blog, 27 Oct 2026)** [S, company claims]:
  - A "vision-demo-action model (VDA)" conditioned "on images and task descriptions … instead of language, we use a demonstration", "trained entirely in simulation without a single pixel of real-world training data".
  - Lineage named as "Implicit Graph Alignment (CoRL 2023) and Instant Policy (ICLR 2025)".
  - Results: 74/74 block placements, 78/78 screwdriver handovers, 97/99 bottle uprighting, tasks it calls "relatively simple".
  - It does not discuss architecture, point clouds, depth or a world model; failures were "caused by a potential collision and kinematic constraints" — [Machenta blog](https://machenta.com/blog/instant-robot-learning)
- **Search for a sequel** [S]: A web search for "Instant Policy 2" or a Vosylius/Johns world model returned nothing — [WebSearch result: mlanthology IP entry](https://mlanthology.org/iclr/2025/vosylius2025iclr-instant)

### Inferences
- [Inf] The lab's trajectory is: local point-patch occupancy features (IGA 2023, IP 2024) → frozen 2D foundation features (SynthICL 2026) → 3D surface points *carrying* foundation features with simulator-supervised correspondence pretraining (Instant-Fold 2026). For a sim-trained world model with privileged geometry, Instant-Fold's recipe is the most relevant. It uses FPS surface points as tokens, each with a position plus a feature, relative 3D attention, and **the simulator's own geometry as the pretraining target** (particle correspondence). The rigid analogue would be: supervise patch features so that the same body-fixed surface point maps to the same feature across time and pose. That is a cheap self-supervised target available in MuJoCo.
- [Inf] SynthICL's argument against point clouds is about *real-sensor* noise and missing colour. It does not apply to a simulator world model fed exact surface samples. It would matter only at real-robot deployment.
- [Inf] Every follow-up repeats IP's "no contact physics in data" limitation. None tests whether these geometry features support dynamics prediction. A surface-point world model for topples would be outside everything this lab has published.

### Gaps
- No public architecture for Machenta VDA; no independent evaluation.
- I did not check Observer-Actor (2511.18140), OP-Gen (2509.06191) or One-Shot Dual-Arm (2503.06831) beyond OP-Gen keyword hits. OP-Gen uses 3D generative meshes for image augmentation, not a new geometry encoder.
- SynthICL and Instant-Fold code releases were not checked.

## Q6. Public code release: what it shows about the encoder

### Takeaway
`github.com/vv19/instant_policy` (last push 5 May 2025) is **inference only**. The model is a compiled `instant_policy.so` (1.5 MB), and weights come from a Google Drive folder that includes `scene_encoder.pt`. There is no training code and no occupancy-pretraining code. The readable occupancy-encoder source is in the IGA repo (`vv19/iga`: `models/occupancy_net.py`, `train_occupancy_net.py`, `utils/reconstruction_dataset.py`, `models/vn_layers.py`).

### Cited Findings
- **README** [Code]: "Code for deploying a pre-trained model". Public calls are `GraphDiffusion(device)`, `set_num_demos`, `set_num_diffusion_steps` (4 by default in `deploy.py` and `deploy_sim.py`), `predict_actions(full_sample)` and `sample_to_cond_demo(demo, num_waypoints, num_points)`. Demos are `{'pcds', 'T_w_es', 'grips'}`, with world-frame segmented point clouds — [vv19/instant_policy](https://github.com/vv19/instant_policy)
- **README tips** [Code]: "Objects of interest should be well segmented", "Tasks should follow Markovian assumption", "two depth cameras placed around the scene worked well" — [vv19/instant_policy README](https://github.com/vv19/instant_policy)
- **Weights** [Code]: `download_weights.sh` runs `gdown --folder https://drive.google.com/drive/folders/1hfyQ0DhZ8sCLrrH7dmE4WLMIibxZGVpI`. The compiled module references `./checkpoints/scene_encoder.pt` — [vv19/instant_policy](https://github.com/vv19/instant_policy)
- **IGA reference code** [Code]: `AutoEncoder` = `Encoder` (a VN PointNet conv over points grouped by nearest FPS centre, with mean pooling) plus `Decoder` (a residual GeLU MLP over [patch feature, sin/cos(query − centre)]). Label: |SDF| < 2 mm. Config: 8 centres, 10 frequencies, dims [·, 512, 512, 512, 768], lr 1e-4, 500k steps — [vv19/iga](https://github.com/vv19/iga)

### Inferences
- [Inf] Reproducing IP's encoder exactly needs either the Drive weights (a frozen `scene_encoder.pt` usable as a feature extractor) or retraining with IGA's open occupancy code, swapping 8→16 centres and dropping Vector Neurons. The IGA code is the practical template for a pretrained local-patch surface encoder in our world model.

### Gaps
- I did not download or inspect `scene_encoder.pt`, so its layer shapes, SA radii and parameter count are unverified.

## Q7. Transferable lessons for replacing a 12-number box summary with surface points (synthesis)

### Takeaway
IP and its precursors support three moves: (a) several local surface patches per object as tokens; (b) relative-position, multi-octave sin/cos edge features in attention with per-relation weights; (c) a patch encoder pretrained on a dense local geometric target. The pretraining should use local occupancy or SDF, or simulator correspondence as in Instant-Fold, rather than learning end-to-end from the sparse task loss. IP also supports predicting rigid motion as keypoint displacements with an SVD readout. It says nothing about physics. Topple prediction from such features is untested anywhere in this lab's work.

### Cited Findings
- **Patches plus relational edges beat dense tokens** [S]: IP uses 16 patch nodes per scene with relative-position edges. Dense fully connected attention failed, and homogeneous weights were "significantly worse" — [IP §3.2, App. H](https://arxiv.org/html/2411.12633v2)
- **Frozen local occupancy pretraining was required** [S]: "Training from scratch did not work at all" — [IP App. H](https://arxiv.org/html/2411.12633v2)
- **Keypoint-displacement output beats quaternions** [S]: decoupled translation and rotation as keypoint flow with SVD is the base; quaternion −37, angle-axis −21 — [IP Table 2](https://arxiv.org/html/2411.12633v2)
- **Multi-octave sin/cos instead of normalisation** [S]: used for both the encoder (10 octaves) and the edges — [IP App. A, E](https://arxiv.org/html/2411.12633v2)
- **Simulator-geometry-supervised features** [S]: Instant-Fold supervises surface-point tokens with simulator particle correspondence — [Instant-Fold §3.1](https://arxiv.org/html/2606.04269)

### Inferences
- [Inf] Concrete mapping for our model:
  - Per object, FPS K centroids on the surface sample (IP used 16 per *scene*; IGA used 8 per *object*). Group by nearest centroid, centre each patch, encode with a small PointNet over sin/cos offsets, and pretrain as a local surface or SDF autoencoder on our object set plus ShapeNet. Then freeze, or fine-tune with a low learning rate as an ablation, since IP found fine-tuning worse.
  - Keep the dynamic state (pose and velocity) on the patch-node positions, or on an object node linked to its patches. Use sin/cos relative-offset edges between patches of different objects, so contact-relevant geometry (gaps, support edges) enters attention directly.
  - Predict next-step patch displacements per object and recover the rigid transform by SVD.
- [Inf] Things IP does not cover, so we must test them ourselves:
  - whether geometry-only features (no mass or COM) suffice. The 12-number box presumably carries extents that surface points also carry, but inertial properties are separate;
  - whether 16 patches resolve thin support edges for topples;
  - whether rotation-dependent (non-equivariant) features hurt for tilted objects. IGA used Vector Neurons, and IP instead re-encoded at each pose, which is costly per rollout step.
- [Inf] Scale check: IP's 10 octaves resolve about 4 mm wavelengths with no normalisation. Our objects (Jenga-like blocks) are a few cm, so the same encoding is plausible without per-object normalisation, and avoiding normalisation keeps absolute size information, which matters for topple thresholds.

### Gaps
- No source in this lab's work evaluates point-patch features on dynamics, contact or topple prediction. Evidence for that has to come from outside this lab (other researchers' scope) or from our own tests.
