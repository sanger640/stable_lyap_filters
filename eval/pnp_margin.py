"""Split idea (b), margin from noise size (user 2026-11-22: "start with b first then a"). Wraps eval/pnp_rss.py (neither it nor pnp_ibe is edited).
Every imagination judgement is run twice with the same 8 copies and the same random draws: once at the usual noise and once with the noise
scaled by RSS_MARGIN=k (the robot's execution-error snippets and the policy's perception error, both x k). The same 8 errors made k times
larger: a move that stays safe under them has a margin from the boundary, not just "0 of 8 today".
Verdict = (copies wrong at 1x, copies wrong at k x), compared 1x first, then k x; stored as one integer score = (COPIES + 1) * w1 + wk, so
  - the first check passes the policy's move only if 0 copies fail at 1x AND at k x (otherwise the trust region edits as usual);
  - the trust region's "fewer copies wrong" and its stop at 0 use the same score: an edit is kept while it lowers w1, or keeps w1 and lowers wk,
    and the search continues until both are 0 (or the usual 5 tries).
At the first check the 1x copies stop early as before (the decision only needs 0 vs >= 1), so ibe_wrong = 9 * w1 there when w1 > 0.
Log decoding (8 copies): w1 = score // 9, wk = score % 9. Combines with every RSS_* switch of pnp_rss (e.g. RSS_IMAG_FRIC=0.5).
usage: <the usual pnp_ibe env> + RSS_MARGIN=3 [RSS_*] python eval/pnp_margin.py run <tag> <seed0> <n> [procs]"""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_rss as R  # noqa: E402

I, W, J = R.I, R.W, R.J
K = float(os.environ.get("RSS_MARGIN", 1))


class FilterMargin(R.FilterDev):
    def _scaled(self, fn, *a, **kw):
        ex = self.cur_ex; n0, s0 = W.NOISE, ex.sigma
        W.NOISE, ex.sigma = n0 * K, s0 * K
        try:
            return fn(*a, **kw)
        finally:
            W.NOISE, ex.sigma = n0, s0

    def imagine(self, a, early=None):
        m = I.COPIES + 1; w1 = super().imagine(a, early=early)
        if w1 and (I.EARLY_STOP if early is None else early):
            return m * w1
        return m * w1 + self._scaled(super().imagine, a, early=early)

    def imagine_cl(self, a):
        m = I.COPIES + 1; w1 = super().imagine_cl(a)
        return m * w1 + self._scaled(super().imagine_cl, a)


if K != 1:
    J.Filter = FilterMargin

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)}[sys.argv[1]]()
