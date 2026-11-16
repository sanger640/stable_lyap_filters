#!/bin/bash
# fixes A (no edit once V < 0) and B (gripper in the critic's action), user 2026-11-15
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1
say() { echo "$* $(date)" >> $L; }
cl() { T=$(env "$@" $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
       ( env "$@" PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 6 && env "$@" $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/fixes_ab.log 2>&1 && say "closed loop $T done" || say "closed loop $T FAILED"; }
say "fixes A/B start"
( env -u PYTHONPATH PYTHONNOUSERSITE=1 JF_GRIP=1 $WPY -B eval/warp_label/sac_sim.py train >> $R/sim_critic_grip.log 2>&1 && say "grip critic trained" || say "grip critic FAILED" ) &
P1=$!
cl JF_SKIP_LOST=1
wait $P1
( JF_GRIP=1 $PY eval/pnp_sjf_critic_acc.py && JF_GRIP=1 $PY eval/pnp_sjf2.py gates && JF_GRIP=1 JF_EDIT=adam $PY eval/pnp_sjf_mn_offline.py ) >> $R/fixes_ab.log 2>&1 && say "grip accuracy/gates/offline done" || say "grip tests FAILED"
cl JF_GRIP=1 JF_SKIP_LOST=1
cl JF_GRIP=1
say "fixes A/B chain done"
