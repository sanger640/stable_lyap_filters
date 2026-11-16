#!/bin/bash
# strictly relative critic inputs (user 2026-11-16), after the fix A/B chain
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_GRIP=1 JF_REL=1
say() { echo "$* $(date)" >> $L; }
until grep -q "fixes A/B chain done" $L; do sleep 60; done
say "rel start"
env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim.py train >> $R/sim_critic_rel.log 2>&1 && say "rel critic trained" || { say "rel critic FAILED"; exit 1; }
( $PY eval/pnp_sjf_critic_acc.py && $PY eval/pnp_sjf2.py gates && JF_EDIT=adam $PY eval/pnp_sjf_mn_offline.py ) >> $R/rel.log 2>&1 && say "rel accuracy/gates/offline done" || say "rel tests FAILED"
T=$(JF_SKIP_LOST=1 $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
( JF_SKIP_LOST=1 PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 6 && JF_SKIP_LOST=1 $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/rel.log 2>&1 && say "closed loop $T done" || say "closed loop $T FAILED"
say "rel chain done"
