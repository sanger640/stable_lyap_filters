#!/bin/bash
# rerun of the gripper-option tests after the Filter rng fix (gates + closed loop with Adam)
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_GRIP=1 JF_SKIP_LOST=1
say() { echo "$* $(date)" >> $L; }
for e in "JF_GRIP_KEEP=1" "JF_DET_TARGET=1" "JF_GRIP_KEEP=1 JF_DET_TARGET=1"; do
  T=$(env $e $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
  ( env $e $PY eval/pnp_sjf2.py gates && env $e PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 8 && env $e $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/grip_opts_tests.log 2>&1 && say "closed loop $T done" || say "tests $T FAILED"
done; say "gripper options tests (rerun) done"
