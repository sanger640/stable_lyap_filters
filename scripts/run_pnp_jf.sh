#!/bin/bash
# Jenga filter (SAC value, as Jenga) on the varied scenes. Waits for the 5 cm labels (pid $1); random-chunk labels; world-model data +
# training on the varied play data; SAC failure margin; SAC value; calibration; gates; closed loop; then the blind-value control.
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/jf; mkdir -p $R; L=$R/chain.log
say() { echo "$* $(date)" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 30; done; say "5 cm labels done ($(ls results/program_b/pnp_v1/labels_vary_play_wide | grep -c npz) files)"
[ -f $R/labels_rand.done ] || {
say "random-chunk labels start"
env -u PYTHONPATH PYTHONNOUSERSITE=1 PNP_VARY=1 /home/corey/wksp/mjwarp_probe/venv/bin/python -B eval/warp_label/warp_label.py all --tag playv --error-model replan --random-moves 3 --out results/program_b/pnp_v1/labels_vary_play_rand >> $R/labels_rand.log 2>&1 || { say "random-chunk labels FAILED"; exit 1; }
touch $R/labels_rand.done; say "random-chunk labels done"; }
WMENV="PNP_VARY=1 PNP_RESULTS=/home/corey/wksp/stable_lyap_filters/results/pnp/vary/jf/wm PNP_V1=/home/corey/wksp/stable_lyap_filters/results/program_b/pnp_vary PNP_TRAIN_TAG=playv PNP_VAL_FROM=110180"
for s in select data "train PNP 0" wgate; do
  [ -f $R/wm_${s%% *}.done ] && continue
  say "wm $s start"; env $WMENV $PY eval/pnp_wm.py $s >> $R/wm_${s%% *}.log 2>&1 || { say "wm $s FAILED"; exit 1; }; touch $R/wm_${s%% *}.done; say "wm $s done"
done
export PNP_VARY=1 PNP_VIEWS=current JF_WIDE=1 JF_UPDATES=${JF_UPDATES:-20000}   # go / no-go value length (fast-iteration rule); 60000 for the registered result
[ -f $R/margin_sac.done ] || { say "margin_sac start"; $PY eval/pnp_jf.py margin_sac >> $R/margin_sac.log 2>&1 || { say "margin_sac FAILED"; exit 1; }; touch $R/margin_sac.done; say "margin_sac done"; }
for B in 0 1; do
  T=jf_sac; [ $B = 1 ] && T=jf_sac_blindV
  ( export JF_BLIND=$B; say "$T sac start"; $PY eval/pnp_jf.py sac && say "$T sac done" && $PY eval/pnp_jf.py calib && $PY eval/pnp_jf.py gates && PNP_ARM=chunk $PY eval/pnp_jf.py run vary_${T}_smoke 130000 60 6 && $PY eval/pnp_jf.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/$T.log 2>&1 || { say "$T FAILED"; exit 1; }
  say "$T done"
done
say "chain done (json results under results/pnp/warp/jf/<arm>/)"
