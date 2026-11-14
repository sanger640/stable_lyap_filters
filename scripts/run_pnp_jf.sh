#!/bin/bash
# Jenga filter on the varied scenes: wait for the 5 cm labels (pid $1), world-model data + training on the varied play data,
# the 5 cm margin, value, calibration, gates, closed loop; then the blind-value control
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/jf; mkdir -p $R; L=$R/chain.log
say() { echo "$* $(date)" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 30; done; say "5 cm labels done ($(ls results/program_b/pnp_v1/labels_vary_play_wide | grep -c npz) files)"
WMENV="PNP_VARY=1 PNP_RESULTS=/home/corey/wksp/stable_lyap_filters/results/pnp/vary/jf/wm PNP_V1=/home/corey/wksp/stable_lyap_filters/results/program_b/pnp_vary PNP_TRAIN_TAG=playv PNP_VAL_FROM=110180"
for s in select data train wgate; do
  say "wm $s start"; env $WMENV $PY eval/pnp_wm.py $s >> $R/wm_$s.log 2>&1 || { say "wm $s FAILED"; exit 1; }; say "wm $s done"
done
export PNP_VARY=1 PNP_VIEWS=current
say "margin 5 cm start"; PNP_WIDE=1 $PY eval/pnp_vary.py margin >> $R/margin_wide.log 2>&1 || { say "margin FAILED"; exit 1; }; say "margin 5 cm done"
for B in 0 1; do
  T=jf; [ $B = 1 ] && T=jf_blindV
  ( export JF_WIDE=1 JF_BLIND=$B; $PY eval/pnp_jf.py value && $PY eval/pnp_jf.py calib && $PY eval/pnp_jf.py gates && PNP_ARM=chunk $PY eval/pnp_jf.py run vary_${T}_smoke 130000 60 6 && $PY eval/pnp_jf.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/$T.log 2>&1 || { say "$T FAILED"; exit 1; }
  say "$T done"
done
say "chain done (json results in results/pnp/warp/vary/jf/<arm>/... see W.RES)"
