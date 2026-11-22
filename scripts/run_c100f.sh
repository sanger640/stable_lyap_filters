#!/bin/bash
# E-miss test, cheap version (user 2026-11-21: "cheap first, full if needed"; pnp_protocol c100_per_layout_data.attempt_2_cheap):
# _C100b's training exactly (3 envs per layout, 20k updates) but start states from 200 play episodes per layout (playg2_c100e) instead of 20.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C100f start"
PLAY_TAG=playg2_c100e PNP_LAYOUTS=@layouts_clutter:100 SIM_ENVS=3 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C100f env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c100f.log 2>&1 || { say "C100f train FAILED"; exit 1; }
say "C100f critic trained"
JF_SUFFIX=_C100f $PY eval/pnp_ibe.py run vary_fresh_C100f 140000 200 16 >> $R/c100f.log 2>&1 || say "C100f eval A-E FAILED"
JF_SUFFIX=_C100f PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C100f 140000 200 16 >> $R/c100f.log 2>&1 || say "C100f eval clutter FAILED"
say "C100f done"
