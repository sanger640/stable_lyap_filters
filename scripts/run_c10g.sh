#!/bin/bash
# matched-compute control (user 2026-11-22; pnp_protocol c10_matched_compute): 10-layout critic trained as long as _C100g (200k updates, 4M buffer).
# Starts after the eval-only C100g follow-ups (PID 836288) so only one job uses the CPU / GPU at a time.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
while kill -0 836288 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "C10g start"
PLAY_TAG=playg2_c10 PNP_LAYOUTS=@layouts_clutter:10 SIM_ENVS=26 JF_UPDATES=200000 JF_BUFFER=4000000 JF_CKPT=20000,50000,100000 JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C10g env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/c10g.log 2>&1 || { say "C10g train FAILED"; exit 1; }
say "C10g critic trained"
JF_SUFFIX=_C10g $PY eval/pnp_ibe.py run vary_fresh_C10g 140000 200 16 >> $R/c10g.log 2>&1 || say "C10g eval A-E FAILED"
JF_SUFFIX=_C10g PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C10g 140000 200 16 >> $R/c10g.log 2>&1 || say "C10g eval clutter FAILED"
say "C10g done"
