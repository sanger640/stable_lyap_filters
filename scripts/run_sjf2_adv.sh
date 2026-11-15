#!/bin/bash
# edit-in-the-loop critic + no clip (user 2026-11-15): two critics (adversarial, control) in parallel, gates, offline for 3 edits each, closed loop for 3 edits each
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1
say() { echo "$* $(date)" >> $L; }
crit() { ( [ "$1" = adv ] && export JF_ADV=1; $PY eval/pnp_sjf2.py sac && $PY eval/pnp_sjf2.py gates ) >> $R/sjf2a_nc_$1.log 2>&1; }
say "adv start"; crit adv & P1=$!; crit ctl & P2=$!; wait $P1 || { say "adv critic FAILED"; exit 1; }; wait $P2 || { say "ctl critic FAILED"; exit 1; }; say "adv + ctl critics done"
for arm in adv ctl; do
  for e in "JF_EDIT=adam" "JF_EDIT=minnorm JF_MN_GAP=hard" "JF_EDIT=minnorm_ls JF_MN_GAP=hard"; do
    ( [ "$arm" = adv ] && export JF_ADV=1; env $e $PY eval/pnp_sjf_mn_offline.py ) >> $R/sjf2a_nc_${arm}_offline.log 2>&1 || say "offline $arm $e FAILED"
  done
done; say "adv offline done"
for arm in adv ctl; do
  for e in "JF_EDIT=adam" "JF_EDIT=minnorm JF_MN_GAP=hard" "JF_EDIT=minnorm_ls JF_MN_GAP=hard"; do
    T=$( ( [ "$arm" = adv ] && export JF_ADV=1; env $e $PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1 ) )
    ( [ "$arm" = adv ] && export JF_ADV=1; export PNP_ARM=chunk; env $e $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 6 && env $e $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/${T}.log 2>&1 && say "closed loop $T done" || say "closed loop $T FAILED"
  done
done; say "adv chain done"
