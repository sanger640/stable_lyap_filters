#!/bin/bash
# No-play-starts ablation (user 2026-11-24 "sure queue it after the wm run"; pnp_protocol state_filter_v2 no_play_starts):
# _C10g's recipe, but training rollouts start only from the 1800 settled initial scenes (cache ..._playg2_c10s0.npz), then A-E + clutter.
# Waits for the Jenga policy-alone chain (PID arg 1) to exit AND for the marker results/program_b/wm_play/WM_RUN_DONE (touched when the
# WM-imagination run is finished), so only one GPU job / eval pool runs at a time.
# usage (repo root): nohup bash scripts/run_c10s0.sh <jenga chain pid> > /dev/null 2>&1 &
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
while kill -0 "$1" 2>/dev/null || [ ! -f results/program_b/wm_play/WM_RUN_DONE ]; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C10s0 start"
PLAY_TAG=playg2_c10s0 PNP_LAYOUTS=@layouts_clutter:10 SIM_ENVS=26 JF_UPDATES=200000 JF_BUFFER=4000000 JF_CKPT=20000,50000,100000 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C10s0 env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c10s0.log 2>&1 || { say "C10s0 train FAILED"; exit 1; }
say "C10s0 critic trained"
JF_SUFFIX=_C10s0 $PY eval/pnp_ibe.py run vary_fresh_C10s0 140000 200 16 >> $R/c10s0.log 2>&1 || say "C10s0 eval A-E FAILED"
JF_SUFFIX=_C10s0 PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C10s0 140000 200 16 >> $R/c10s0.log 2>&1 || say "C10s0 eval clutter FAILED"
say "C10s0 done"
