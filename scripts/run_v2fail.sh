#!/bin/bash
# option A (user 2026-11-16): simulator critic trained on the scoring failure definition, then the closed loop with imagine-before-editing
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_FAILV2=1
say() { echo "$* $(date)" >> $L; }
say "v2fail critic start"
env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/v2fail.log 2>&1 && say "v2fail critic trained" || { say "v2fail critic FAILED"; exit 1; }
( export JF_SKIP_LOST=1 PNP_ARM=chunk; $PY eval/pnp_ibe.py run vary_sjf2a_s20_g99_nc_sim_v2fail_sl_ibe_smoke 130000 60 16 && $PY eval/pnp_ibe.py compare vary_smoke_policy vary_sjf2a_s20_g99_nc_sim_v2fail_sl_ibe_smoke smoke_vs_policy ) >> $R/v2fail.log 2>&1 && say "v2fail closed loop done" || say "v2fail closed loop FAILED"
