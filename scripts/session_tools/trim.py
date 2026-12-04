p='/home/corey/wksp/stable_lyap_filters/paper/rss2027/main.tex'; s=open(p).read()
R=[
# abstract
(r'''behaviour-cloned policy by 76--81\% on fresh seeds in cluttered scenes, and by 71--73\% on 50 held-out layouts
and on scanned household containers, while task success rises. Ablations show the imagination, not the critic, carries the
decision: editing on the critic alone is no better than no filter. Imagination may be coarse in time, mass or friction, but optimistic
geometry hurts, and an online adapter that infers physics from the robot's own motion recovers 68--73\% of the protection lost
to wrong physics.''',
 r'''behaviour-cloned policy by about 80\% in cluttered scenes and by over 70\% on held-out layouts and scanned household
containers, while task success rises. The imagination, not the critic, carries the decision: editing on the critic alone is no
better than no filter. Imagination may be coarse in time, mass or friction, but optimistic geometry hurts, and an online
adapter that infers physics from the robot's own motion recovers most of the protection lost to wrong physics.'''),
# fig 1 caption
(r'''\caption{\textbf{(a)} Placing a tall red block beside a tall neighbour (layout B, same seed): the policy alone topples the
neighbour; with the filter the episode succeeds (lines: the held block's path while lowering, red without and green with the
filter). \textbf{(b)} Every 0.2\,s the filter checks the policy's next two commands $a_\pi$. \emph{1:} the critic, trained once
on task-free play, passes the move if $Q(s,a_\pi) > 0.9\,V(s)$; here it flags ($Q = -0.44$, $0.9\,V = 0.54$). \emph{2:} the move
is imagined in eight copies of the scene, each with its own perception and execution error, for 2\,s (the move, 1\,s of the
policy, 1\,s holding still); shown are their end states, red if a neighbour toppled or an object left the table. Seven of eight
fail. A trust region edits $a_\pi$ (right of centre, side view): each step moves the command at most 8.5\,mm (dashed circles) and
is kept only if fewer copies fail with the filter acting inside them (7, 2, 0 of 8; crosses: rejected tries). Centre: the held
block now and after each move, to scale; the edit keeps it clear of the neighbour. There is no fallback controller. Decision
re-run with the copies recorded.}''',
 r'''\caption{\textbf{(a)} Placing a tall red block beside a tall neighbour, same seed: the policy alone topples the neighbour;
with the filter the episode succeeds (lines: the held block's path). \textbf{(b)} The filter checks the policy's next move
$a_\pi$. \emph{1:} a critic trained once on task-free play flags it. \emph{2:} eight noisy copies of the scene imagine the move
and the policy's continuation; their end states show the neighbour toppled in seven. A trust region edits $a_\pi$ step by step
(dashed circles), keeping a step only if fewer copies fail (crosses: rejected steps); the edited move keeps the block clear of
the neighbour (centre, side view to scale) and no copy fails. There is no fallback controller.}'''),
# method: critic
(r'''safety margin is $\ell = -1$ if any of eight noisy copies of a transition shows a new failure event and $+1$ otherwise; the
discount anneals from 0.85 to 0.99; the copy with the lowest target value continues. Start states come from \emph{generic play}
on 10 generated clutter layouts: task-free random place, push and hover primitives with execution and perception noise, each
play episode ending at its first failure (180 training episodes per layout). Play supplies scenes more than states: starting the critic's rollouts only
from the first state of each play episode gives the same filter (54 vs 56 failures per 1000 episodes, development
seeds). The critic never sees the evaluation layouts or policies. At run''',
 r'''safety margin is $\ell = -1$ if any of eight noisy copies of a transition shows a new failure event and $+1$ otherwise, and
the worst copy continues. Start states come from \emph{generic play} on 10 generated clutter layouts: task-free random place,
push and hover primitives with execution and perception noise. Play supplies scenes more than states: starting the critic only
from each play episode's first state gives the same filter. The critic never sees the evaluation layouts or policies. At run'''),
# method: edit
(r'''eight copies \emph{with the filter acting inside them}, and accepted if fewer copies go wrong. The radius starts at the median per-command step of the
play data, doubles after a good step and shrinks after a poor one; the search stops when no copy goes wrong. If no''',
 r'''eight copies \emph{with the filter acting inside them}, and accepted if fewer copies go wrong. The radius grows after a good
step and shrinks after a poor one; the search stops when no copy goes wrong. If no'''),
# setting
(r'''re-planned every 0.8\,s. The filter sees the privileged state $s$ (poses and velocities of up to eight objects, hand target,
gripper) and checks''', r'''re-planned every 0.8\,s. The filter sees the privileged state $s$ (object poses and velocities, hand target, gripper) and checks'''),
# tasks caption
(r'''\caption{\textbf{Training and test scenes.} The critic is trained once, on generic play in 10 generated clutter layouts
(task-free place, push and hover primitives; here a push knocks a block over, which play may do). Without retraining, the
filter is tested with two policies it never saw on ten clutter scenes, 50 held-out generated layouts and
scanned household containers. Right: the three-block extraction task of the latent filter (Sec.~\ref{sec:latent}).}''',
 r'''\caption{\textbf{Training and test scenes.} The critic is trained once, on task-free play (here a push knocks a block over,
which play may do). Without retraining, the filter is tested with two policies it never saw on clutter scenes, held-out
layouts and scanned household containers. Right: the block-extraction task of the latent filter (Sec.~\ref{sec:latent}).}'''),
# setup
(r'''Scenes (Fig.~\ref{fig:tasks}): ten clutter scenes, reported together: five hand-designed (a box into a gap, a tall block by a tall
neighbour, a cylinder into a corner, a box near the table edge, a flat block among three) and five dense with 5--7 neighbours; 50 held-out generated layouts; and
20 scenes with nine scanned household jars and bottles~\cite{downs2022google}. Every episode draws random gaps, poses and noise.''',
 r'''Scenes (Fig.~\ref{fig:tasks}): ten clutter scenes with one to seven neighbours, 50 held-out generated layouts, and scenes with
scanned household jars and bottles~\cite{downs2022google}; every episode draws random gaps, poses and noise.'''),
(r'''demonstrations (never seen by the filter). We report failures and successes per 1000 episodes and paired McNemar tests;
H1 uses fresh seeds never used during development, the ablations development seeds.''',
 r'''demonstrations (never seen by the filter). H1 uses fresh seeds never used during development.'''),
# H1
(r'''filter cuts failures by 76\% for the scripted policy and by 81\% for the unseen BC policy, fixing 395 and 338 of 2000 paired
episodes on fresh seeds while causing four and one; success rises in every row. On 50 layouts and on scanned
containers no part of the filter was trained on, failures fall by 71\% and 73\%. Edits are rare: 0.4--0.6 edited chunks per
episode.''',
 r'''filter cuts failures by 76\% for the scripted policy and 81\% for the unseen BC policy, and causes almost none (five in 4000
paired episodes); success rises in every row. On held-out layouts and scanned containers failures fall by over 70\%. Edits are
rare: less than one edited chunk per episode.'''),
# compute caption
(r'''no filter (\textsf{X}); four copies match eight; imagining at every check without the critic's gate (squares) buys little at
3--4$\times$ the rollouts.}''', r'''no filter (\textsf{X}); four copies match eight; imagining at every check without the critic's gate buys little at
three times the rollouts.}'''),
# H2
(r'''imagination, gives 267 failures per 1000 episodes, no better than the policy alone (265) and far from the full filter (61). The critic
flags most lowering moves next to neighbours; the copies veto these false alarms, and without them every flag becomes a
$\sim$14\,mm edit that pushes the object into its neighbours. The critic still pays for itself: imagining at every check
lowers failures only slightly (47 vs 61) at 3.4$\times$ the rollouts. Four copies match eight (62) at half the cost; two
copies lose protection (80). Taking the worst copy matters: a majority vote gives 74, and editing only when the copies
disagree (1--7 of 8) gives 227, because moves that fail in every copy pass.''',
 r'''imagination, is no better than the policy alone (267 vs 265 failures per 1000 episodes, against 61 for the full filter). The
critic flags most lowering moves next to neighbours; the copies veto these false alarms, and without them every flag becomes an
edit that pushes the object into its neighbours. The critic still pays for itself: imagining at every check lowers failures only
slightly at three times the rollouts. Four copies match eight. Taking the worst copy matters: a majority vote, or editing only
when the copies disagree, protects less, because moves that fail in most or all copies pass.'''),
# Fig A paragraph
(r'''with the hand still and eight perturbed copies per state. The simulator's topple boundary lies on the energy separatrix through
the balance point (mean deviation $0.11^\circ$); a block falling back fast instead rocks over its far edge. The critic raises no
false alarm on this grid and flags 68\% of the states that tip forward, with its flag line above the separatrix, but none of
those that fall back. Play rarely produces such states, and neither does the policy: in 474 development episodes where the
policy alone toppled a neighbour, the first topple fell back once.''',
 r'''with the hand still and eight perturbed copies per state. The simulator's topple boundary lies on the energy separatrix through
the balance point; a block falling back fast instead rocks over its far edge. The critic raises no false alarm and flags most
states that tip forward, but none that fall back. Play rarely produces such states, and neither does the policy: its topples
almost never fall back (1 in 474).'''),
# H3
(r'''nothing. Mass and friction errors of a factor two keep 64--85\% of the protection. Geometry errors are asymmetric: imagined
neighbours 20\% taller keep 76\%, 20\% shorter only 36\%. Shorter imagined neighbours leave clearance that does not
exist; in 133 of the 278 failures this causes, the filter never edits because no copy fails. Neighbour positions off
by 1\,cm keep 54\%: the filter needs sub-centimetre perception of what it protects.''',
 r'''nothing, and mass or friction errors of a factor two keep most of the protection. Geometry errors are asymmetric: imagined
neighbours 20\% taller keep most of it, 20\% shorter only a third, because they leave clearance that does not exist and no copy
fails. Neighbour positions off by 1\,cm halve it: the filter needs sub-centimetre perception of what it protects.'''),
# H4
(r'''adapter's posterior the filter recovers 73\% (slippery) and 68\% (heavy) of the gap to an oracle that knows the true
physics. Nothing is identifiable before contact; for these two errors the true candidate is found by the end of the grasp in
95--100\% of episodes.
When nothing is wrong, the adapter costs little (67 vs 61 failures per 1000 episodes).''',
 r'''adapter's posterior the filter recovers about 70\% of the gap to an oracle that knows the true physics. Nothing is
identifiable before contact, but the true physics is found by the end of the grasp. When nothing is wrong, the adapter costs
little.'''),
# latent
(r'''it by gradient through the world model and value, with no fallback. In a pre-registered comparison on 600 paired episodes at
twice the measured execution noise, this value let 25 neighbours topple, against 73 for a value trained on labelled failures
inside the same filter, at equal success (473 vs 476); the policy alone let 110 topple, with 448 successes.''',
 r'''it by gradient through the world model and value, with no fallback. In a pre-registered comparison at twice the measured
execution noise, this value let 25 neighbours topple, against 73 for a value trained on labelled failures inside the same
filter and 110 for the policy alone, at equal success.'''),
# limitations
(r'''imagination costs 90--180 rollouts per episode (CPU, not yet real-time); the critic only flags failure modes that play produces;''',
 r'''imagination is not yet real-time; the critic only flags failure modes that play produces;'''),
]
for a,b in R:
    assert a in s, "MISSING: " + a[:90]
    s=s.replace(a,b)
open(p,'w').write(s); print("applied", len(R))
