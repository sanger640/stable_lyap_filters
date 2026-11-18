#!/bin/bash
# generic play (user 2026-11-17): record on F-O, start states, critic, then the 1000 fresh episodes on A-E
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl
say() { echo "$* $(date)" >> $L; }
say "generic play record start"
PNP_LAYOUTS=FGHIJKLMNO $PY eval/generic_play.py record playg 110000 200 >> $R/generic_play.log 2>&1 && say "generic play recorded" || { say "generic play record FAILED"; exit 1; }
PLAY_TAG=playg PNP_LAYOUTS=FGHIJKLMNO env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim.py starts >> $R/generic_play.log 2>&1 && say "generic play starts done" || { say "generic play starts FAILED"; exit 1; }
PLAY_TAG=playg PNP_LAYOUTS=FGHIJKLMNO SIM_ENVS=26 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_L10g env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/generic_play.log 2>&1 && say "generic play critic trained" || { say "generic play critic FAILED"; exit 1; }
JF_SUFFIX=_L10g $PY eval/pnp_ibe.py run vary_fresh_L10g 140000 200 16 >> $R/generic_play.log 2>&1 && say "generic play eval done" || say "generic play eval FAILED"
