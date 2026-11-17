#!/bin/bash
# gripper option A on the corrected label (user 2026-11-16), then the closed loop with imagination
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_FAILV2=1 JF_GRIP=1 JF_GRIP_KEEP=1
say() { echo "$* $(date)" >> $L; }
say "gripper A (corrected label) start"
env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/gripA2.log 2>&1 && say "gripper A critic trained" || { say "gripper A critic FAILED"; exit 1; }
( export JF_SKIP_LOST=1 JF_IBE_EARLY=1 PNP_ARM=chunk; $PY eval/pnp_ibe.py run vary_sjf2a_s20_g99_nc_gripk_sim_v2fail_sl_ibe_smoke 130000 60 16 && $PY eval/pnp_ibe.py compare vary_smoke_policy vary_sjf2a_s20_g99_nc_gripk_sim_v2fail_sl_ibe_smoke smoke_vs_policy ) >> $R/gripA2.log 2>&1 && say "gripper A closed loop done" || say "gripper A closed loop FAILED"
