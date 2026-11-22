#!/bin/bash
# boundary restarts (user 2026-11-22; pnp_protocol boundary_restarts): _C100f's recipe + 30% restarts from split states + 30% split rows per batch.
# Starts after the 10-layout control (run_c10g.sh, PID 852641) so only one GPU job runs at a time.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
while kill -0 852641 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C100bs start"
PLAY_TAG=playg2_c100e PNP_LAYOUTS=@layouts_clutter:100 SIM_ENVS=3 JF_BS_RESTART=0.3 JF_BS_REPLAY=0.3 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C100bs env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2_bs.py train >> $R/c100bs.log 2>&1 || { say "C100bs train FAILED"; exit 1; }
say "C100bs critic trained"
JF_SUFFIX=_C100bs $PY eval/sep_phase.py critic >> $R/c100bs.log 2>&1 || say "C100bs phase portrait FAILED"
JF_SUFFIX=_C100bs $PY eval/pnp_ibe.py run vary_fresh_C100bs 140000 200 16 >> $R/c100bs.log 2>&1 || say "C100bs eval A-E FAILED"
JF_SUFFIX=_C100bs PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C100bs 140000 200 16 >> $R/c100bs.log 2>&1 || say "C100bs eval clutter FAILED"
say "C100bs done"
