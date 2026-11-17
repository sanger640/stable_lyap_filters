#!/bin/bash
# faster critic training (user 2026-11-17): trial, then g4 (GPU call, checkpoint at 10k) and g8 (8 updates per simulated step), then 1000 fresh episodes each
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk JF_TRAIN_GRAPH=1
say() { echo "$* $(date)" >> $L; }
tr() { env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train; }
say "fasttrain trial start"
( JF_UPDATES=200 JF_CKPT=100 JF_UTD=8 JF_SUFFIX=_ftrial tr && JF_SUFFIX=_ftrial_u100 $PY eval/pnp_ibe.py run vary_trial_ftrain 140000 1 5 ) >> $R/fasttrain.log 2>&1 || { say "fasttrain trial FAILED"; exit 1; }
rm -f results/program_b/pnp_vary_state/value_sjf2a_s20_g99_nc_gripk_sim_v2fail_ftrial*.pt; say "fasttrain trial done"
JF_CKPT=10000 JF_SUFFIX=_g4 tr >> $R/fasttrain.log 2>&1 && say "fasttrain g4 trained" || { say "fasttrain g4 FAILED"; exit 1; }
JF_UTD=8 JF_SUFFIX=_g8 tr >> $R/fasttrain.log 2>&1 && say "fasttrain g8 trained" || { say "fasttrain g8 FAILED"; exit 1; }
for a in g4_u10000 g4 g8; do
  JF_SUFFIX=_$a $PY eval/pnp_ibe.py run vary_fresh_$a 140000 200 16 >> $R/fasttrain.log 2>&1 && say "fasttrain eval $a done" || say "fasttrain eval $a FAILED"
done
say "fasttrain all done"
