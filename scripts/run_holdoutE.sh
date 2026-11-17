#!/bin/bash
# roadmap step 2 (user 2026-11-17): critic trained without layout E; trial (tiny critic, 5 episodes), then the real critic and the 1000 fresh episodes
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python; WPY=/home/corey/wksp/mjwarp_probe/venv/bin/python
source scripts/best_filter_env.sh; export JF_HOLDOUT=E PNP_ARM=chunk
say() { echo "$* $(date)" >> $L; }
if [ "$1" = trial ]; then
  say "holdoutE trial start"
  JF_UPDATES=200 env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/holdoutE.log 2>&1 || { say "holdoutE trial critic FAILED"; exit 1; }
  $PY eval/pnp_ibe.py run vary_trial_hoE 140000 1 5 >> $R/holdoutE.log 2>&1 && say "holdoutE trial done" || say "holdoutE trial FAILED"
else
  say "holdoutE critic start"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 $WPY -B eval/warp_label/sac_sim2.py train >> $R/holdoutE.log 2>&1 && say "holdoutE critic trained" || { say "holdoutE critic FAILED"; exit 1; }
  $PY eval/pnp_ibe.py run vary_fresh_hoE 140000 200 16 >> $R/holdoutE.log 2>&1 && say "holdoutE fresh1000 done" || say "holdoutE fresh1000 FAILED"
fi
