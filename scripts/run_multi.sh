#!/bin/bash
# one GPU model for the box layouts (user 2026-11-17): retrain the default critic this way, then the 1000 fresh episodes
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk JF_TRAIN_GRAPH=1 JF_MULTI=1 JF_SUFFIX=_m4
say() { echo "$* $(date)" >> $L; }
say "multi critic start"
env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/multi.log 2>&1 && say "multi critic trained" || { say "multi critic FAILED"; exit 1; }
$PY eval/pnp_ibe.py run vary_fresh_m4 140000 200 16 >> $R/multi.log 2>&1 && say "multi eval done" || say "multi eval FAILED"
