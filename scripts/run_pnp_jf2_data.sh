#!/bin/bash
# extra-view world-model data (split render / encode), decision latents per view, then one world model per view (steep, side)
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/jf2; L=$R/chain.log; export PNP_VARY=1
say() { echo "$* $(date)" >> $L; }
step() { local n=$1; shift; [ -f $R/$n.done ] && return 0; say "$n start"; "$@" >> $R/$n.log 2>&1 || { say "$n FAILED"; exit 1; }; touch $R/$n.done; say "$n done"; }
step vdata $PY eval/pnp_vdata.py data steep,side 24
for v in steep side; do for t in playv gatev; do step enc_${v}_$t $PY eval/pnp_vdata.py enc $v $t; done; done
for v in steep side; do
  VE="PNP_V1=/home/corey/wksp/stable_lyap_filters/results/program_b/pnp_vary_$v PNP_RESULTS=/home/corey/wksp/stable_lyap_filters/results/pnp/vary/jf2/wm_$v PNP_TRAIN_TAG=playv PNP_VAL_FROM=110180 FAST_TRAIN_Z_ON_CPU=0"
  step wm_train_$v env $VE $PY eval/pnp_wm.py train PNP 0
  step wm_gate_$v env $VE $PY eval/pnp_wm.py wgate
done
say "data chain done"
