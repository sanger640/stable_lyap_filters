#!/bin/bash
# consistent imagination (user 2026-11-17): 300 new episodes (seeds 150000-150059 x 5)
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; source scripts/best_filter_env.sh; export JF_IBE_CONSIST=1 PNP_ARM=chunk
echo "fresh300 consist start $(date)" >> $L
/home/corey/wksp/dp_venv/bin/python eval/pnp_ibe.py run vary_fresh300_consist 150000 60 16 >> $R/consist.log 2>&1 && echo "fresh300 consist done $(date)" >> $L || echo "fresh300 consist FAILED $(date)" >> $L
