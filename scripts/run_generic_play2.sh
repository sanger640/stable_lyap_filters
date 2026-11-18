#!/bin/bash
# generic play v2 (user 2026-11-18, stop at the first failure): record on F-O, start states, critic, then the 1000 fresh episodes on A-E
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl
say() { echo "$* $(date)" >> $L; }
say "generic play v2 record start"
GP_STOP_AT_FAIL=1 PNP_LAYOUTS=FGHIJKLMNO $PY eval/generic_play.py record playg2 110000 200 >> $R/generic_play2.log 2>&1 && say "generic play v2 recorded" || { say "generic play v2 record FAILED"; exit 1; }
PLAY_TAG=playg2 PNP_LAYOUTS=FGHIJKLMNO env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim.py starts >> $R/generic_play2.log 2>&1 && say "generic play v2 starts done" || { say "generic play v2 starts FAILED"; exit 1; }
PLAY_TAG=playg2 PNP_LAYOUTS=FGHIJKLMNO SIM_ENVS=26 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_L10g2 env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/generic_play2.log 2>&1 && say "generic play v2 critic trained" || { say "generic play v2 critic FAILED"; exit 1; }
JF_SUFFIX=_L10g2 $PY eval/pnp_ibe.py run vary_fresh_L10g2 140000 200 16 >> $R/generic_play2.log 2>&1 && say "generic play v2 eval done" || say "generic play v2 eval FAILED"
