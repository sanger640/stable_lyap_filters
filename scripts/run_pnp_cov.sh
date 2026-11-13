#!/bin/bash
# label v2 + coverage: wait for the 64-future lowering labels (pid $1), then image and blind arms: train, gates, 300-episode closed loop
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/warp/cov2; mkdir -p $R; L=$R/chain.log
say() { echo "$* $(date)" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 20; done; say "labels done ($(ls results/program_b/pnp_v1/labels_chunk_warp_low64 | grep -c npz) files)"
export PNP_VIEWS=current
$PY eval/pnp_cov.py prep >> $R/prep.log 2>&1 || { say "prep FAILED"; exit 1; }; say "prep done"
for B in 0 1; do
  T=current; [ $B = 1 ] && T=current_blind; mkdir -p $R/$T
  ( export PNP_BLIND=$B; $PY eval/pnp_cov.py margin && $PY eval/pnp_cov.py gates && PNP_ARM=chunk $PY eval/pnp_cov.py run cov2_${T}_smoke 95000 60 6 && $PY eval/pnp_cov.py compare smoke_policy cov2_${T}_smoke smoke_vs_policy ) >> $R/$T/run.log 2>&1 || { say "$T FAILED"; exit 1; }
  say "$T done"
done
say "chain done"
