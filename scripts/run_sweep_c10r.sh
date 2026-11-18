#!/bin/bash
# re-run the N=10 arm of the layout sweep (its critic diverged to NaN at ~2.5k updates; trainer now guarded), after the sweep chain
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
until grep -q "sweep all done\|sweep N=100.*FAILED" $L; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
TL=t0,t1,t2,t3,t4; LAY=@layouts_clutter:10
say "sweep N=10 rerun start"
PLAY_TAG=playg2_c10 PNP_LAYOUTS=$LAY SIM_ENVS=26 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C10r env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/sweep_c10r.log 2>&1 || { say "sweep N=10 rerun critic FAILED"; exit 1; }
say "sweep N=10 rerun critic trained"
JF_SUFFIX=_C10r $PY eval/pnp_ibe.py run vary_fresh_C10r 140000 200 16 >> $R/sweep_c10r.log 2>&1 || say "sweep N=10 rerun eval A-E FAILED"
JF_SUFFIX=_C10r PNP_LAYOUTS=$TL $PY eval/pnp_ibe.py run vary_clut_C10r 140000 200 16 >> $R/sweep_c10r.log 2>&1 || say "sweep N=10 rerun eval clutter FAILED"
say "sweep N=10 rerun done"
