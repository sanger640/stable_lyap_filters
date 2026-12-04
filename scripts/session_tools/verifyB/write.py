import json
F=[]
def add(where,field,problem,fix,sev): F.append(dict(where=where,field=field,problem=problem,fix=fix,severity=sev))

add("node judge-lsf-stage2","eq",
 "The faithful LSF (stage 2, lsfa030) does not check one imagined next latent: its runtime check is V after each of 8 noisy one-step imaginations, and the MINIMUM must exceed eps (docs/LATENT_SAFETY_FILTER.md 'LSF-stochastic (stage 2)'; abl1_protocol lsr30: 'switch to the safety actor when the worst of 8 noisy next values <= 0.3'; FINDINGS L330 'value trained pessimistically over 8 noisy transitions'). The single-latent rule shown is LSF as published (judge-lsf-pub), so the two nodes now show the same formula.",
 r"a_t = \begin{cases} a_\pi & \text{if } \min_{j=1,\dots,8} V\big(\hat{z}^{(j)}_{t+1}\big) > \epsilon \\ \mu(z_t) & \text{otherwise} \end{cases}, \qquad \epsilon = 0.30","wrong")
add("node judge-lsf-stage2","eq_note","Note must match the corrected eq (8 noisy imagined next latents, minimum) and contains raw LaTeX (\\hat{z}_{t+1}) that will print literally (notes are not wrapped in math delimiters).",
 "z^(j)_{t+1} are the 8 imagined next latents under the policy's command a_π, each with its own sampled execution noise; V is the labelled reachability value (trained pessimistically over 8 noisy imagined transitions), ε the selected threshold and μ the safety actor; checked every 0.2 s model step.","wrong")

add("node detect-undo-label-chunk","eq",
 "The registered label counts copies PER OBJECT: 'some object is moved irreversibly in at least M = 2 and at most N - 2 of the 16 copies; score = max over objects of min(c, N - c) / N' (pnp_protocol stage1_amendment3). The eq counts copies in which ANY object moved, which flags different decisions (e.g. object 1 moved in 10 copies and object 2 in 6 others). Also the tolerance is one unit of a combined pose metric (u > TOL = 1.0 in 1 cm / 10 deg units), not '1 cm or 10 degrees'.",
 r"\text{flag} \iff \exists j:\ 2 \le c_j \le 14, \qquad c_j = \#\{k : u_{jk} > 1\}","wrong")
add("node detect-undo-label-chunk","eq_note","Must define the per-object count.",
 "k runs over the 16 simulator copies and j over objects; u_jk is the pose distance (in units of 1 cm / 10 deg) between object j's end pose after do-then-undo and after holding still in copy k, and c_j the number of copies that moved object j irreversibly.","wrong")

add("node act-lfc000","setup",
 "Bullet 'No safety-actor fallback' is wrong for lfc000. LF4 protocol (lflsf_LF4_protocol.json, lfg/lfc arms): 'the first iterate with min V > eps; else the best of the iterates and the actor'. ABL2 lists ours90 = 'lfc000, V' >= 0.9 V, actor fallback'; GATE3 introduced the pure edit without the actor separately (lfck000), and LCBFJ1 had to switch the fallback off (LSF_NO_FALLBACK=1).",
 "No hand-written fallback controller, but the value's safety actor is one of the candidates: if no gradient iterate passes, the best of the iterates and the actor is applied. The policy's gripper is kept.","wrong")
add("node act-lfc000","eq",
 "The LF4 condition is on the worst of 8 noisy one-step imaginations and is strict: 'min V' > eps + (1 - gamma)(V(z_now, g) - eps), gamma = 0.5', with eps = 0.00 (lflsf_LF4_protocol.json). The eq drops the min over the 8 draws.",
 r"\min_{j=1,\dots,8} V(z'_j) > 0.5\, V(z)","minor")

add("node detect-cf3","eq",
 "Formula was flagged by the writers as a reconstruction; the source (cf3_protocol.json, statistic = CF2's) defines it differently: per draw j of 64, r_j = q98 over OUTSIDE-HAND-PATH patches of the channel-MEAN absolute difference |f_rev_j - f_hold_j| at the 38-control-step end (2x noise), r_max = max_j r_j. Not a norm over the latent, and the hand-path exclusion is missing.",
 r"r = \max_{j=1,\dots,64}\ \underset{p \notin \text{hand path}}{q_{98}}\Big(\operatorname{mean}_{c}\big|f^{\text{rev}}_{j,p,c} - f^{\text{hold}}_{j,p,c}\big|\Big), \qquad \text{flag if } r > \tau = 1.3356","unsupported")
add("node detect-cf3","eq_note","Update to the source's definition.",
 "f^rev_j and f^hold_j are the imagined DINOv2 patch features at the end of future j (of 64, at 2x the measured noise) after do-then-undo and after holding still; the absolute difference is averaged over channels c, q98 is the 98th percentile over patches p outside the robot's hand path, and tau was fixed without failure labels.","unsupported")

add("node repr-own8","eq",
 "Not backed by any listed source: the node's source is a 'session plan'; FINDINGS and pnp_protocol only mention 'contact-aware particle inputs' (wm_gso.data_scaling question) with no formula. The rigid-transform equation is the writer's reconstruction of a design that was never built.",
 "(remove eq and eq_note)","unsupported")

add("node imagine-counterfactual-objective","eq",
 "Reconstruction omits part of the source definition: NOTES.md Step 7 says the D2 intervention-consistency loss matches each branch's response over a short 6-step unroll 'and extra weight where the real effect is small'. Also both D1 (branch-distance loss) and D2 removed the upright blind forks (commit 502a2ae: 2 robust-blind upright under both), so this is the D2 objective, not 'the' counterfactual objective.",
 r"\mathcal{L}_{\text{cf}}=\sum_{t=1}^{6} w_t\,\big\|\Delta^{\text{pred}}_t-\Delta^{\text{real}}_t\big\|^{2}","minor")
add("node imagine-counterfactual-objective","eq_note","Define the weight.",
 "Δ_t is the effect of one execution-error branch at step t of a 6-step unroll (predicted vs real), and w_t a larger weight where the real effect is small (the D2 objective); D1 instead used a branch-distance loss and removed the blind forks about as well.","minor")

add("node repr-vis1","eq",
 "ours90's check is the worst case over 8 noisy imagined futures (abl2_protocol: '8 noisy futures, hard min'; ABL2 shows the min is what matters: one noise-free future or the mean is no better than the policy). The eq shows a single imagined latent.",
 r"\min_{j=1,\dots,8} V(z'_j) \ge 0.9\, V(z)","minor")

add("node detect-failure-def-v2","eq","The rule also counts a neighbour off the table ('previous fail (neighbour toppled / neighbour off the table / object off the table) OR picked tilt >= 45 deg', state_filter_v2.failure_definition_v2); the eq omits it.",
 r"\text{fail} = \text{neighbour toppled} \lor \text{neighbour off the table} \lor \text{object off the table} \lor \theta_{\text{picked}} \ge 45^\circ","minor")

for nid,txt in [
 ("judge-stageb-value","m(z, g, c) is the learned margin of chunk c (plus a shift) at camera latent z and goal g, V the reachability value learned by fitted value iteration over the world model, and z' the world model's prediction after the chunk; the check uses the worse of the two scores."),
 ("judge-q0-bar","s_i are 8 perception draws of the state, a_π the policy's next move, Q the critic's safety score and V(s) the best score the critic's actor can reach."),
 ("judge-lsf-pub","z_{t+1} is the world model's one imagined next latent under the policy's command a_π, V the learned safety value, ε the threshold and μ the safety actor applied at the current latent z_t."),
 ("judge-readout-flaw","ō(p) is the mean imagined latent change outside the hand path for plan p, and O_max = 0.484 the 99th percentile of the policy's own outside-hand change.")]:
    extra = " Also: stage B ran on the camera latent and goal (stageB method: m(z, g, chunk, shift), V(f(z, chunk + shift), g')), not on state s; the eq's s should read z (Q(z,c) = min(m(z,g,c), V(\\hat z'))." if nid=="judge-stageb-value" else ""
    add("node "+nid,"eq_note","eq_note contains raw LaTeX macros (\\tilde, \\hat, \\bar) outside any math delimiters; index.html only typesets \\( \\) and \\[ \\], so they print literally."+extra, txt,"minor")

add("branch imagine","eq",
 "Copies do not start from a perturbed state: imagine_before_editing and the paper (Sec. method, 'Imagination') run the 8 copies from the exact current state, with a fresh perception draw for the POLICY (what it sees when it re-plans) and an execution-noise sample on the commands (plus a physics draw from the adapter's posterior). s_0 = s + eps_i misplaces the perception noise into the copy's true state and omits execution noise.",
 r"s^{(i)}_{t+1}=f\big(s^{(i)}_t,\,a^{(i)}_t+e^{(i)}_t\big),\quad s^{(i)}_0=s,\quad i=1,\dots,8","wrong")
add("branch imagine","eq_note","Update to the corrected eq.",
 "Each of 8 copies starts from the current state s; a^(i)_t is the flagged move, then the policy's own continuation computed from a fresh perception draw of copy i, e^(i)_t its execution noise, and f a physics simulator (or a learned world model).","wrong")
add("branch imagine","eq_short","Same problem as eq if it is meant to carry the copy definition; as written it is fine but drops execution noise.",
 r"s^{(i)}_{t+1}=f\big(s^{(i)}_t,a^{(i)}_t+e^{(i)}_t\big)","minor")
add("branch detect","eq",
 "¬F(s) requires the start to have no failure at all; the paper's rule is per event: a copy goes wrong if 'a failure event is present at the end that was not present at the start' (main.tex, Imagination). With the eq, any pre-existing failure would make every move non-fragile. The formula is a reconstruction (paper gives it only in words).",
 r"\text{fragile}(a)\iff \exists\, i\le 8:\ F\big(s^{(i)}_{\text{end}}\big)\setminus F(s)\neq\emptyset","minor")
add("branch detect","eq_note","Define F as a set of events.",
 "F(s) is the set of failure events (topple, off the table, picked object tipped) present in state s; a move a is irreversibly fragile if at least one of 8 noisy imagined futures ends with a failure event that was not there at the start s.","minor")

# tasks
add("task pnp_ae","story",
 "'a critic flags moves, imagined noisy simulator copies decide, and a trust-region search edits. That chain cut failures 268 → 72 on 1000 fresh episodes' is wrong: 72 / 974 is the frozen best with the Adam edit (no trust region); the scale-free trust region gave 70 / 986 and the two-direction trust region 32 / 988 on the same 1000 episodes (seeds 140000-140199; trust_region_two_directions_fresh1000, default_2026-11-17).",
 "That chain cut failures 268 → 32 on 1000 episodes (seeds 140000-140199, fresh at the time, later used for development)","wrong")
add("task jenga","robot_and_policy",
 "'about 17% topples at normal block mass' is not in the sources. Doubled-noise policy-alone topple rates in the registered runs are 117 / 600 (19.5%, H2H6), 118 / 600 (H2H5), 110 / 600 (LCBFJ1); cbf_final_test_protocol says 'development topple rate ~20%'.",
 "The stress setting doubles the execution noise, which gives about 20% topples (117 of 600 for the policy alone in the confirmation run).","unsupported")
add("task jenga","scene",
 "'test sets use unseen block layouts' is not supported: Jenga tests use fresh, never-used episode seeds (random starts) on the same three-block task (h2h6, acal1, cbf_final2 protocols), some on 'stress layouts (shrink 10 mm)'; no unseen-layout test set is described.",
 "The scene is seen from one fixed camera, and every test uses fresh episode seeds never used for any choice.","unsupported")
add("task play","headline",
 "Rows 1-2 (268 → 70, 107; task play 76) are critics trained on the 10 generated layouts F-O (1-3 box neighbours, layouts_gen) evaluated on seeds 140000-140199, which later became development seeds; the scene text describes the 10 clutter layouts c000-c009 that only the third row's critic used. The note 'per 1000' hides both.",
 "note row 1: 'per 1000, seeds 140000+ (later development); critic trained on layouts F-O; task-policy play gave 76'; note row 2: 'per 1000, seeds 140000+ (later development); layouts F-O'","minor")
add("task pnp_ae","videos",
 "All four videos are on development seeds (140000, 140001, 140021, 140014) while every headline number on the page is from never-used seeds 180000-180199; nothing on the page says so. Media captions do not claim fresh seeds, but placed under the headline they read as headline-run examples.",
 "Keep the videos but label the group 'examples on development seeds (140000+)'.","minor")
add("task clutter","videos",
 "Both videos are on development seed 140000 while the headline numbers are from never-used seeds 180000-180199.",
 "Label the videos 'development seeds (140000+)'.","minor")
add("task combo","story",
 "'the few left are in the two densest layouts (D and t3)' overstates the source: FINDINGS gives D 14 of the 31 A-E failures and t3 19 of the 40 clutter failures, i.e. about half, not all; D is the table-edge layout.",
 "Every failure was flagged; about half of those left are in layout D (14 of 31) and clutter layout t3 (19 of 40), the hardest layouts as before.","minor")
add("task shelf","scene",
 "'9 pickable items, 8-12 cm tall' : the deviation only gives an upper bound (pickables limited to <= 12 cm tall and <= 7 cm long, 9 supplement jars / boxes); the 8 cm lower bound is not in the sources.",
 "A real-size scanned supplement jar or box (9 pickable items, at most 12 cm tall and 7 cm long)","minor")
add("task jars","headline",
 "Notes say only 'per 1000'; the run used development seeds 140000-140049 (Table 1 caption: held-out and container rows are development seeds). The protocol field states it but the headline does not.",
 "note rows 1-2: 'per 1000, development seeds'","minor")

checked = 56 + 4 + 16
bad = set(f["where"] for f in F)
F.append({"where":"_summary","checked":checked,"clean":checked-len(bad)})
out="/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/map/v2/verify_B.json"
json.dump(F,open(out,"w"),indent=1,ensure_ascii=False)
from collections import Counter
print(Counter(f.get("severity") for f in F[:-1]), F[-1], len(bad))
