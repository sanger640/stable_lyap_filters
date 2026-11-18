#!/bin/bash
# layout scaling sweep (user 2026-11-18): baselines on the clutter test set, then N = 10, 30, 100 generated layouts with generic play v2
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
TL=t0,t1,t2,t3,t4
say "sweep baselines start"
PNP_ARM=policy PNP_LAYOUTS=$TL $PY eval/pnp_ibe.py run vary_clut_policy 140000 200 16 >> $R/sweep.log 2>&1 || say "sweep policy baseline FAILED"
PNP_LAYOUTS=$TL $PY eval/pnp_ibe.py run vary_clut_AE 140000 200 16 >> $R/sweep.log 2>&1 && say "sweep baselines done" || say "sweep A-E critic on clutter FAILED"
for N in 10 30 100; do
  case $N in 10) PER=200; ENVS=26;; 30) PER=67; ENVS=9;; 100) PER=20; ENVS=3;; esac
  LAY=@layouts_clutter:$N
  say "sweep N=$N start"
  GP_STOP_AT_FAIL=1 PNP_LAYOUTS=$LAY $PY eval/generic_play.py record playg2_c$N 110000 $PER >> $R/sweep.log 2>&1 || { say "sweep N=$N record FAILED"; exit 1; }
  PLAY_TAG=playg2_c$N PNP_LAYOUTS=$LAY env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim.py starts >> $R/sweep.log 2>&1 || { say "sweep N=$N starts FAILED"; exit 1; }
  PLAY_TAG=playg2_c$N PNP_LAYOUTS=$LAY SIM_ENVS=$ENVS JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_C$N env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/sweep.log 2>&1 || { say "sweep N=$N critic FAILED"; exit 1; }
  say "sweep N=$N critic trained"
  JF_SUFFIX=_C$N $PY eval/pnp_ibe.py run vary_fresh_C$N 140000 200 16 >> $R/sweep.log 2>&1 || say "sweep N=$N eval A-E FAILED"
  JF_SUFFIX=_C$N PNP_LAYOUTS=$TL $PY eval/pnp_ibe.py run vary_clut_C$N 140000 200 16 >> $R/sweep.log 2>&1 || say "sweep N=$N eval clutter FAILED"
  say "sweep N=$N done"
done
say "sweep all done"
