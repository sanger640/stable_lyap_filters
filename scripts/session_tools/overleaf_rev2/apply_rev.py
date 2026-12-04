import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
R = []
def r(old, new):
    R.append((old, new))

# ---- Fig. 1 split into Fig. 1 (episode, one column) and Fig. 2 (the filter at one decision, numbered steps)
r(r"""\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{figs/fig1.pdf}
\caption{\textbf{(a)} Placing a tall red block beside a tall neighbour: the policy alone topples the neighbour;
with the filter the episode succeeds (lines: the held block's path). \textbf{(b)} The filter checks the policy's next move
$a_\pi$. \emph{1:} a critic trained once on task-free play flags it. \emph{2:} eight noisy copies of the scene imagine the move
and the policy's continuation; their end states show the neighbour toppled in seven. A trust region edits $a_\pi$ step by step
(dashed circles), keeping a step only if fewer copies fail (crosses: rejected steps); the edited move keeps the block clear of
the neighbour and no copy fails. There is no fallback controller.}
\label{fig:pipeline}
\end{figure*}
""", r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figs/fig1a.pdf}
\caption{Placing a tall red block beside a tall neighbour. The policy alone topples the neighbour; with the filter the
episode succeeds. Lines: the held block's path (solid: this run, dashed: the other run).}
\label{fig:episode}
\end{figure}

\begin{figure*}[t]
\centering
\includegraphics[width=0.86\textwidth]{figs/fig1b.pdf}
\caption{\textbf{The filter at one decision} (every 0.2\,s), numbered as the subsections of Sec.~\ref{sec:method}.
\emph{1:} the critic checks the policy's next move $a_\pi$; it is sent to the robot unless it is flagged. \emph{2:} a flagged
move is imagined in eight copies of the scene, simulators started from noisy estimates of the state; the neighbour topples in
seven. \emph{3:} a trust region edits $a_\pi$ step by step (dashed circles), keeping a step only if fewer copies fail (crosses:
rejected steps); the edited move keeps the block clear of the neighbour and no copy fails. There is no fallback controller.}
\label{fig:pipeline}
\end{figure*}
""")
r(r"still topple a neighbour (Fig.~\ref{fig:pipeline}a).", r"still topple a neighbour (Fig.~\ref{fig:episode}).")
r(r"Hemrick et al.~\cite{hamrick2017metacontrol}", r"Hamrick et al.~\cite{hamrick2017metacontrol}")
r(r"""over to manipulation~\cite{wang2026manidreams}, and""", r"""over to manipulation~\cite{wang2026manidreams}, learned world models can be tested as such an engine by whether their futures
branch where physics does~\cite{budhwani2026branching}, and""")
r(r"has two parts (Fig.~\ref{fig:pipeline}b).", r"has two parts (Fig.~\ref{fig:pipeline}).")
r(r"""we roll out the move, followed by the task policy's own continuation, in eight copies
of the scene, each perturbed by perception and execution error, and accept""", r"""we roll out the move, followed by the task policy's own continuation, in eight copies
of the scene (simulators started from noisy estimates of the state, each with its own perception and execution error), and accept""")
# ---- related work
r(r"""look closer; the decision to edit the policy (and if so how) is made by imagination.""", r"""look closer; the decision to edit the policy (and if so how) is made by imagination, and an edit only ever shifts the
task policy's commanded hand position: no other controller takes over.""")
r(r"and sort out arbitrary policies", r"and screen arbitrary policies")
r(r"capture the constraints that matter or not~\cite{kim2025how}.", r"capture the constraints that matter~\cite{kim2025how}.")
r(r"our approach needs neither, although is so far", r"our approach needs neither, although it is so far")
r(r"is Sim2CBF~\cite{knoedler2026sim2cbf} who simulates", r"is Sim2CBF~\cite{knoedler2026sim2cbf}, which simulates")
# ---- method
r(r"""A task policy $\pi$ sends a Cartesian hand target and a gripper command every $\Delta t$, in chunks of $H$ commands that it
re-plans every $H\Delta t$. Then, the filter checks the policy's next $m$ commands, $a_\pi$ at every $m\Delta t$. It sees the privileged
state $s$ (object poses and velocities, hand target, gripper) and may query $\pi$ inside imagination to roll out its
continuation, but learns nothing about it. Values for all symbols are given in Sec.~\ref{sec:exp}.""",
r"""A task policy $\pi$ sends a command every $\Delta t$: a Cartesian hand-position target and a gripper command. It plans in
chunks of $H$ commands and re-plans after each chunk. Every $m\Delta t$, with $m\le H$, the filter checks the policy's next $m$
commands together; we call them the policy's \emph{move} $a_\pi$. The filter sees the \emph{privileged state} $s$: the
simulator's object poses and velocities, hand target and gripper state, observed with perception noise, instead of camera
images. It treats $\pi$ as a black box: inside imagination it calls $\pi$ for the commands $\pi$ would send next, but nothing in
the filter is trained on $\pi$ or its data. Values for all symbols are given in Sec.~\ref{sec:exp}.""")
r(r"""We define the following behaviors as irreversible outcomes (i.e. failures) for rigid objects: i) a neighbour""",
  r"""We define the following events as irreversible outcomes, i.e., failures, for rigid objects: (i) a neighbour""")
r(r"table, or ii) the manipulated object", r"table, or (ii) the manipulated object")
r(r"Let $\mathcal{F}(s)$ be the set of such events present in state $s$.", r"Let $\mathcal{F}(s)$ be the set of failure events present in state $s$.")
r(r"plausible futures under perception and execution error end with an event not in $\mathcal{F}(s)$.", r"plausible futures under perception and execution error end with a failure event not in $\mathcal{F}(s)$.")
r(r"""\subsection{Critic: when to imagine}
The critic (Fig.~\ref{fig:pipeline}b, step 1) is a reachability-style value~\cite{fisac2019bridging,hsu2021safety} trained by
soft actor-critic~\cite{haarnoja2018soft} in MuJoCo Warp~\cite{mujocowarp} with the discounted safety Bellman target
\begin{equation}
Q(s,a) = (1-\gamma)\,\ell(s) + \gamma\min\{\ell(s),\,V(s')\},
\end{equation}
where $V(s) = Q(s,\mu(s))$ for the learned actor $\mu$, the safety margin is $\ell(s)=-1$ if any of $K$ noisy copies of the transition shows a new
failure event and $+1$ otherwise, and $s'$ is the worst copy's next state. Start states come from \emph{generic play} on $N_p$
generated clutter layouts: task-free random place, push and hover primitives with execution and perception noise. Play supplies
scenes more than states: starting the critic only from each play episode's first state gives the same filter. The critic never
sees the evaluation layouts or policies. At run time a move passes unchanged if
\begin{equation}
\min_{i\le K} Q(\hat s_i, a_\pi) > \beta\, V(s),
\end{equation}
where $\hat s_i$ are $K$ perception draws of $s$.""",
r"""\subsection{Step 1, when to imagine: the critic}
The critic (Fig.~\ref{fig:pipeline}, step 1) is a safety Q-function, a reachability-style value~\cite{fisac2019bridging,hsu2021safety}:
$Q(s,a)$ estimates how safe the scene stays if the robot executes move $a$ in state $s$ and then acts as safely as it can; values
near $+1$ mean no failure ahead, near $-1$ a failure. It is trained by soft actor-critic~\cite{haarnoja2018soft} in MuJoCo
Warp~\cite{mujocowarp} with the discounted safety Bellman target
\begin{equation}
Q(s,a) = (1-\gamma)\,\ell(s) + \gamma\min\{\ell(s),\,V(s')\}.
\end{equation}
Here the \emph{transition} is a single move: from $s$, move $a$ is simulated $K$ times with independent noise; the safety margin
$\ell(s)$ is $-1$ if any of the $K$ shows a new failure event and $+1$ otherwise, and $s'$ is the worst of the $K$ next states.
$V(s)=Q(s,\mu(s))$ is the value of a state, the safety of the best move the critic knows, where $\mu$ is the actor trained with
the critic; $\mu$ only serves to train the critic and never acts on the robot. Start states come from \emph{task-free play} on
$N_p$ generated clutter layouts: random place, push and hover primitives with execution and perception noise. The critic never
sees the evaluation layouts or policies. At run time the critic checks the policy's move on $K$ \emph{perception draws}
$\hat s_i$, samples of the state with perception noise of the measured size. The move is sent to the robot unchanged if
\begin{equation}
\min_{i\le K} Q(\hat s_i, a_\pi) > \beta\, V(s),
\end{equation}
i.e., if even under the worst draw it keeps at least a fraction $\beta\in(0,1)$ of the state's value, a discrete-time control
barrier condition~\cite{ames2019control} with decay rate $1-\beta$. Otherwise the move is \emph{flagged}.""")
r(r"""\subsection{Imagination: what is safe}
A flagged move is imagined in $K$ copies of the scene (Fig.~\ref{fig:pipeline}b, step 2), each a separate physics simulator with
a fresh perception draw and an execution-noise sample from the measured error model. Copy $k$ executes the move $a$, lets the
policy carry on for $T_c$ (its re-plans included), then holds still for $T_h$, and ends in state $s_k^T$. The number of copies
that go wrong is
\begin{equation}
n(a) = \sum_{k=1}^{K} \mathbf{1}\big[\mathcal{F}(s_k^T)\setminus\mathcal{F}(s)\neq\emptyset\big].
\end{equation}
If $n(a_\pi)=0$ the move passes: the copies veto the critic's false alarms. Otherwise the move is edited.""",
r"""\subsection{Step 2, what is safe: imagination}
A flagged move is imagined in $K$ \emph{copies} of the scene (Fig.~\ref{fig:pipeline}, step 2). A copy is a separate physics
simulator started from its own perception draw of $s$, in which commands are executed with a sample of execution noise from the
measured error model; each copy gives one noisy rollout. For a candidate move $a$ (the policy's $a_\pi$ or, in step 3, an edit),
copy $k$ executes $a$, lets the policy carry on for a continuation horizon $T_c$ (its re-plans included), then holds the robot
still for a settling horizon $T_h$ so that anything set in motion comes to rest, and ends in state $s_k^{\mathrm{end}}$. The
number of copies that end with a new failure is
\begin{equation}
n(a) = \sum_{k=1}^{K} \mathbf{1}\big[\mathcal{F}(s_k^{\mathrm{end}})\setminus\mathcal{F}(s)\neq\emptyset\big].
\end{equation}
If $n(a_\pi)=0$, $a_\pi$ is sent unchanged: the copies veto the critic's false alarm. Otherwise the move is edited.""")
r(r"""\subsection{Edit without fallback}
The edit offsets the hand positions of $a_\pi$ by $\delta$ inside a trust region $\|\delta\|\le r$ (Fig.~\ref{fig:pipeline}b,
dashed circles). Candidate steps follow the critic's gradient $\nabla_a Q$ and, as a second direction, an Adam path on the same
objective. A candidate is accepted if it lowers $n$, now counted with the filter acting inside the copies; $r$ grows after an
accepted step and shrinks otherwise, and the search stops at $n=0$. If no candidate improves on $a_\pi$, the policy's move is
kept. No backup or safety policy is ever substituted.""",
r"""\subsection{Step 3: edit without fallback}
The edit adds an offset $\delta$ to the hand-position targets of $a_\pi$, inside a trust region $\|\delta\|\le r$
(Fig.~\ref{fig:pipeline}, step 3, dashed circles). Each step tries two candidates of length up to $r$: one along the critic's
gradient $\nabla_a Q$, and one from ten steps of the Adam optimiser~\cite{kingma2015adam} on the same objective, which moves on
where the raw gradient stalls. A candidate is accepted if it lowers $n$, now counted with the filter acting inside the copies;
$r$ grows after an accepted step and shrinks otherwise, and the search stops at $n=0$. If no candidate improves on $a_\pi$, the
policy's move is kept. The robot thus only ever executes the policy's command or a small offset of it; no backup or safety
policy is ever substituted.""")
r(r"After each window of $T_w$ of", r"After each window of duration $T_w$ of")
r(r"and the failure taxonomy is hand-written for rigid objects", r"and the failure definition is hand-written for rigid objects")
for old, new in R:
    n = s.count(old)
    assert n == 1, (n, old[:80])
    s = s.replace(old, new)
open(dst, "w").write(s)
print("applied", len(R), "edits")
