#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; source scripts/best_filter_env.sh; export JF_TR_2DIR=1 PNP_ARM=chunk
echo "fresh1000 trust region 2 directions start $(date)" >> $L
/home/corey/wksp/dp_venv/bin/python eval/pnp_ibe.py run vary_fresh_tr2 140000 200 16 >> $R/fresh1000.log 2>&1 && echo "fresh1000 trust region 2 directions done $(date)" >> $L || echo "fresh1000 trust region 2 directions FAILED $(date)" >> $L
