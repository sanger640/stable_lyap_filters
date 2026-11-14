#!/bin/bash
# varied scenes, edits up to 5 cm: wide Warp labels (re-plan), then image and blind arms
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/wide; mkdir -p $R; L=$R/chain.log; export PNP_VARY=1 PNP_WIDE=1 PNP_VIEWS=current
say() { echo "$* $(date)" >> $L; }
say "labels start"; env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/corey/wksp/mjwarp_probe/venv/bin/python -B eval/warp_label/warp_label.py all --tag playv --wide --error-model replan --out results/program_b/pnp_v1/labels_vary_play_wide >> $R/labels.log 2>&1 || { say "labels FAILED"; exit 1; }; say "labels done"
( PNP_ARM=policy $PY eval/pnp_vary.py run vary_smoke_policy 130000 60 24 ) >> $R/policy.log 2>&1 || { say "policy FAILED"; exit 1; }; say "policy done"
for B in 0 1; do
  T=current; [ $B = 1 ] && T=current_blind; mkdir -p $R/$T
  ( export PNP_BLIND=$B; $PY eval/pnp_vary.py margin && $PY eval/pnp_vary.py gates && PNP_ARM=chunk $PY eval/pnp_vary.py run vary_${T}_smoke 130000 60 6 && $PY eval/pnp_vary.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/$T/run.log 2>&1 || { say "$T FAILED"; exit 1; }
  say "$T done"
done
say "chain done (json results in results/pnp/warp/wide/vary/<arm>/)"
