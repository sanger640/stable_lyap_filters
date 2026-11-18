#!/bin/bash
# 10 generated training layouts (user 2026-11-17): play data, start states, critic on F-O, then the 1000 fresh episodes on A-E
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl
say() { echo "$* $(date)" >> $L; }
say "layouts10 play start"
PNP_LAYOUTS=FGHIJKLMNO $PY eval/pnp_wm.py record playv 110000 200 play >> $R/layouts10.log 2>&1 && say "layouts10 play done" || { say "layouts10 play FAILED"; exit 1; }
PNP_LAYOUTS=FGHIJKLMNO env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim.py starts >> $R/layouts10.log 2>&1 && say "layouts10 starts done" || { say "layouts10 starts FAILED"; exit 1; }
PNP_LAYOUTS=FGHIJKLMNO SIM_ENVS=26 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_L10 env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/layouts10.log 2>&1 && say "layouts10 critic trained" || { say "layouts10 critic FAILED"; exit 1; }
JF_SUFFIX=_L10 $PY eval/pnp_ibe.py run vary_fresh_L10 140000 200 16 >> $R/layouts10.log 2>&1 && say "layouts10 eval done" || say "layouts10 eval FAILED"
