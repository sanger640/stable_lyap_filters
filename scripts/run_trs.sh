#!/bin/bash
# trust region with the simulator check (user 2026-11-16): 41 version now, gripper options after their chain
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_SKIP_LOST=1 JF_EDIT=tr JF_TR_CHECK=sim
say() { echo "$* $(date)" >> $L; }
cl() { T=$(env "$@" $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
       ( env "$@" PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 16 && env "$@" $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/trs.log 2>&1 && say "closed loop $T done" || say "closed loop $T FAILED"; }
say "trust region (simulator check) start"
cl JF_X=0
until grep -q "gripper options chain done" $L; do sleep 60; done
cl JF_GRIP=1 JF_GRIP_KEEP=1; cl JF_GRIP=1 JF_DET_TARGET=1; cl JF_GRIP=1 JF_GRIP_KEEP=1 JF_DET_TARGET=1
say "trust region (simulator check) chain done"
