#!/bin/bash
# States that matter, critic side (pnp_protocol state_filter_v2 states_that_matter.critic; side comparison, not RSS): _C10g's recipe with the
# start cache playg2_c10m (play starts + an equal number of pre-failure copy states). Waits for the no-play ablation chain (PID arg 1) and
# the cache file. Then Fig. A grids for _C10m and A-E + clutter (dev seeds 140000, 1000 each).
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
C=results/program_b/pnp_vary_state/sim_starts_c000-c009x10_playg2_c10m.npz
while kill -0 "$1" 2>/dev/null || [ ! -f $C ]; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C10m start"
PLAY_TAG=playg2_c10m PNP_LAYOUTS=@layouts_clutter:10 SIM_ENVS=26 JF_UPDATES=200000 JF_BUFFER=4000000 JF_CKPT=20000,50000,100000 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C10m env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c10m.log 2>&1 || { say "C10m train FAILED"; exit 1; }
say "C10m critic trained"
JF_SUFFIX=_C10m $PY eval/sep_phase.py critic >> $R/c10m.log 2>&1; say "C10m Fig. A grid done"
JF_SUFFIX=_C10m $PY eval/pnp_ibe.py run vary_fresh_C10m 140000 200 16 >> $R/c10m.log 2>&1 || say "C10m eval A-E FAILED"
JF_SUFFIX=_C10m PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C10m 140000 200 16 >> $R/c10m.log 2>&1 || say "C10m eval clutter FAILED"
say "C10m done"
