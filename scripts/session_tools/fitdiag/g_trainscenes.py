"""screen arm A (no-op fix) on 20 TRAINING scenes (0-19) instead of the held-out ones: memorisation vs no use of context"""
import os, sys, numpy as np
sys.path.insert(0, "eval")
import wm_icwm3g as G
import wm_icwm2_shuf as SH
B = G.B; TR = np.arange(20)
_r0, _d0 = B._rows, SH.donors
B._rows = lambda D, va: _r0(D, TR)
SH.donors = lambda D, va: _d0(D, TR)
B.evalb(sys.argv[1], sys.argv[2:])
