#!/bin/bash
# E-miss test (user 2026-11-20): N=100 critic with the SAME per-layout data as N=10 (200 play episodes and 26 training envs per layout;
# the sweep gave N=100 only 20 and 3). Runs after tonight's evals free the CPU / GPU. Fallback if the GPU runs out of memory:
# 13 envs per layout and 40k updates (same transitions per layout).
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
while kill -0 100955 2>/dev/null || kill -0 106693 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
LAY=@layouts_clutter:100; TL=t0,t1,t2,t3,t4
say "C100e start"
GP_STOP_AT_FAIL=1 PNP_LAYOUTS=$LAY $PY eval/generic_play.py record playg2_c100e 110000 200 >> $R/c100e.log 2>&1 || { say "C100e record FAILED"; exit 1; }
PLAY_TAG=playg2_c100e PNP_LAYOUTS=$LAY env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim.py starts >> $R/c100e.log 2>&1 || { say "C100e starts FAILED"; exit 1; }
say "C100e play + starts done"
if ! PLAY_TAG=playg2_c100e PNP_LAYOUTS=$LAY SIM_ENVS=26 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C100e env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c100e.log 2>&1; then
  say "C100e train 26 envs FAILED (see c100e.log); fallback 13 envs x 40k updates"
  PLAY_TAG=playg2_c100e PNP_LAYOUTS=$LAY SIM_ENVS=13 JF_UPDATES=40000 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C100e env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c100e.log 2>&1 || { say "C100e train fallback FAILED"; exit 1; }
fi
say "C100e critic trained"
JF_SUFFIX=_C100e $PY eval/pnp_ibe.py run vary_fresh_C100e 140000 200 16 >> $R/c100e.log 2>&1 || say "C100e eval A-E FAILED"
JF_SUFFIX=_C100e PNP_LAYOUTS=$TL $PY eval/pnp_ibe.py run vary_clut_C100e 140000 200 16 >> $R/c100e.log 2>&1 || say "C100e eval clutter FAILED"
say "C100e done"
