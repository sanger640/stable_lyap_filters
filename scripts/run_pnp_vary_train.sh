#!/bin/bash
# scene variation: wait for the labels (pid $1), label check, then image and blind arms: margin, gates, 300-episode closed loop
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary; L=$R/train.log; export PNP_VARY=1 PNP_VIEWS=current
say() { echo "$* $(date)" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 20; done; grep -q "playv done" $R/labels.log || { say "labels did not finish"; exit 1; }
$PY eval/pnp_vary.py labelcheck >> $R/labelcheck.log 2>&1 || { say "labelcheck FAILED"; exit 1; }; say "labelcheck done"
( PNP_ARM=policy $PY eval/pnp_vary.py run vary_smoke_policy 130000 60 24 ) >> $R/policy.log 2>&1 || { say "policy FAILED"; exit 1; }; say "policy done"
for B in 0 1; do
  T=current; [ $B = 1 ] && T=current_blind; mkdir -p $R/$T
  ( export PNP_BLIND=$B; $PY eval/pnp_vary.py margin && $PY eval/pnp_vary.py gates && PNP_ARM=chunk $PY eval/pnp_vary.py run vary_${T}_smoke 130000 60 6 && $PY eval/pnp_vary.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/$T/run.log 2>&1 || { say "$T FAILED"; exit 1; }
  say "$T done"
done
say "chain done"
