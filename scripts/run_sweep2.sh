#!/bin/bash
# layout scaling sweep (user 2026-11-18): baselines on the clutter test set, then N = 10, 30, 100 generated layouts with generic play v2
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
TL=t0,t1,t2,t3,t4
say "sweep v2 (njmax 1024) start"
for N in 10 30 100; do
  case $N in 10) PER=200; ENVS=26;; 30) PER=67; ENVS=9;; 100) PER=20; ENVS=3;; esac
  LAY=@layouts_clutter:$N
  say "sweep v2 N=$N start"
  true
  true
  PLAY_TAG=playg2_c$N PNP_LAYOUTS=$LAY SIM_ENVS=$ENVS JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C${N}b env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/sweep2.log 2>&1 || { say "sweep v2 N=$N critic FAILED"; exit 1; }
  say "sweep v2 N=$N critic trained"
  JF_SUFFIX=_C${N}b $PY eval/pnp_ibe.py run vary_fresh_C${N}b 140000 200 16 >> $R/sweep2.log 2>&1 || say "sweep v2 N=$N eval A-E FAILED"
  JF_SUFFIX=_C${N}b PNP_LAYOUTS=$TL $PY eval/pnp_ibe.py run vary_clut_C${N}b 140000 200 16 >> $R/sweep2.log 2>&1 || say "sweep v2 N=$N eval clutter FAILED"
  say "sweep v2 N=$N done"
done
say "sweep v2 all done"
# then: the default A-E critic retrained exactly as before (eager, one model per layout, 4 objects) but with the larger constraint buffer
say "default critic njmax retrain start"
( unset PNP_NOBJ; JF_SUFFIX=_nj env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train ) >> $R/sweep2.log 2>&1 || { say "default critic njmax FAILED"; exit 1; }
( unset PNP_NOBJ; JF_SUFFIX=_nj $PY eval/pnp_ibe.py run vary_fresh_nj 140000 200 16 ) >> $R/sweep2.log 2>&1 && say "default critic njmax eval done" || say "default critic njmax eval FAILED"
