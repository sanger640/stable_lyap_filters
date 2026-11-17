#!/bin/bash
# consistent imagination (user 2026-11-17): trial of 10 episodes, then 300 new episodes
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; source scripts/best_filter_env.sh; export JF_IBE_CONSIST=1 PNP_ARM=chunk
PY=/home/corey/wksp/dp_venv/bin/python
echo "consist trial start $(date)" >> $L
$PY eval/pnp_ibe.py run vary_trial_consist 150000 2 10 >> $R/consist.log 2>&1 && echo "consist trial done $(date)" >> $L || { echo "consist trial FAILED $(date)" >> $L; exit 1; }
