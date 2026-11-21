#!/bin/bash
# resume after the 2026-11-21 00:01 OOM hang: the re-baseline and the C10 no-skip eval ran at the same time (2 x 16 workers x ~4.7 GB > 125 GB RAM),
# workers were OOM-killed and both pools hung at 745 / 760 of 1000 rows. Runs are seeded and resume by (config, ep), so finished rows stay.
# Strictly one 16-worker pool at a time: re-baseline -> C10 no-skip (A-E, clutter) -> C100e retrain + eval.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
echo "resume chain start $(date)" >> $L
bash scripts/run_default_nosl.sh
( source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
  echo "C10 nosl start $(date)" >> $L
  JF_SUFFIX=_C10b $PY eval/pnp_ibe.py run vary_fresh_C10b_nosl 140000 200 16 >> $R/noskip.log 2>&1 || echo "C10 nosl A-E FAILED $(date)" >> $L
  JF_SUFFIX=_C10b PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C10b_nosl 140000 200 16 >> $R/noskip.log 2>&1 || echo "C10 nosl clutter FAILED $(date)" >> $L
  echo "C10 nosl done $(date)" >> $L )
bash scripts/run_c100e.sh
