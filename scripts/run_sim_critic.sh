#!/bin/bash
# critic trained in the real simulator (user 2026-11-15): train (warp venv), then blind control training in parallel with the main critic's tests (dp_venv)
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1
say() { echo "$* $(date)" >> $L; }
wtrain() { env -u PYTHONPATH PYTHONNOUSERSITE=1 "$@" $WPY -B eval/warp_label/sac_sim.py train; }
say "sim critic start"; wtrain >> $R/sim_critic.log 2>&1 || { say "sim critic FAILED"; exit 1; }; say "sim critic trained"
( wtrain JF_BLIND=1 >> $R/sim_critic_blind.log 2>&1 && JF_BLIND=1 $PY eval/pnp_sjf_critic_acc.py >> $R/sim_critic_blind.log 2>&1 && say "sim blind control done" || say "sim blind control FAILED" ) &
( $PY eval/pnp_sjf_critic_acc.py && $PY eval/pnp_sjf2.py gates ) >> $R/sim_critic_tests.log 2>&1 && say "sim critic accuracy + gates done" || say "sim critic accuracy/gates FAILED"
for e in "JF_EDIT=adam" "JF_EDIT=minnorm JF_MN_GAP=hard" "JF_EDIT=minnorm_ls JF_MN_GAP=hard"; do env $e $PY eval/pnp_sjf_mn_offline.py >> $R/sim_critic_tests.log 2>&1 || say "sim offline $e FAILED"; done; say "sim offline done"
for e in "JF_EDIT=adam" "JF_EDIT=minnorm JF_MN_GAP=hard" "JF_EDIT=minnorm_ls JF_MN_GAP=hard"; do
  T=$(env $e $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
  ( env $e PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 6 && env $e $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/sim_critic_tests.log 2>&1 && say "sim closed loop $T done" || say "sim closed loop $T FAILED"
done; wait; say "sim chain done"
