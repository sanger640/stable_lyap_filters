#!/bin/bash
# gripper options A only / C only / A+C on the 41 version (user 2026-11-16): three critics in parallel, then tests
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_GRIP=1
say() { echo "$* $(date)" >> $L; }
tr() { env -u PYTHONPATH PYTHONNOUSERSITE=1 "$@" $WPY -B eval/warp_label/sac_sim.py train; }
say "gripper options start"
tr JF_GRIP_KEEP=1 >> $R/grip_A.log 2>&1 & P1=$!
tr JF_DET_TARGET=1 >> $R/grip_C.log 2>&1 & P2=$!
tr JF_GRIP_KEEP=1 JF_DET_TARGET=1 >> $R/grip_AC.log 2>&1 & P3=$!
wait $P1; wait $P2; wait $P3; say "gripper option critics trained"
for e in "JF_GRIP_KEEP=1" "JF_DET_TARGET=1" "JF_GRIP_KEEP=1 JF_DET_TARGET=1"; do
  T=$(env $e JF_SKIP_LOST=1 $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
  ( env $e $PY eval/pnp_sjf_critic_acc.py && env $e JF_SKIP_LOST=1 $PY eval/pnp_sjf2.py gates && env $e JF_SKIP_LOST=1 PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 6 && env $e JF_SKIP_LOST=1 $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/grip_opts_tests.log 2>&1 && say "closed loop $T done" || say "tests $T FAILED"
done; say "gripper options chain done"
