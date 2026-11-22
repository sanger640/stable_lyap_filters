#!/bin/bash
# E-miss test, full version (user 2026-11-21: "cheap first, full if needed"; pnp_protocol c100_per_layout_data.attempt_3_full):
# _C100f plus 10x updates (200k) and 10x replay buffer (4M): the 10-layout critic's data and gradient steps per layout. ~10-11 h training.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C100g start"
PLAY_TAG=playg2_c100e PNP_LAYOUTS=@layouts_clutter:100 SIM_ENVS=3 JF_UPDATES=200000 JF_BUFFER=4000000 JF_CKPT=20000,50000,100000 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C100g env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c100g.log 2>&1 || { say "C100g train FAILED"; exit 1; }
say "C100g critic trained"
JF_SUFFIX=_C100g $PY eval/pnp_ibe.py run vary_fresh_C100g 140000 200 16 >> $R/c100g.log 2>&1 || say "C100g eval A-E FAILED"
JF_SUFFIX=_C100g PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C100g 140000 200 16 >> $R/c100g.log 2>&1 || say "C100g eval clutter FAILED"
say "C100g done"
