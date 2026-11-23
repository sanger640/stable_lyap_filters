#!/bin/bash
# split idea (c) (user 2026-11-23; pnp_protocol frac_label_c): _C10g's recipe with the fraction-of-copies label, 100k updates, checkpoint 50k.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C10fr start"
PLAY_TAG=playg2_c10 PNP_LAYOUTS=@layouts_clutter:10 SIM_ENVS=26 JF_UPDATES=100000 JF_BUFFER=4000000 JF_CKPT=50000 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_FRACLABEL=1 JF_SUFFIX=_C10fr env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c10fr.log 2>&1 || { say "C10fr train FAILED"; exit 1; }
say "C10fr critic trained"
