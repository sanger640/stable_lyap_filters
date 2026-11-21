#!/bin/bash
# re-baseline (user 2026-11-20): new default (skip-when-lost removed) on the 1000 fresh episodes, paired vs vary_fresh_tr2 (32 / 988, with skip)
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl
echo "default nosl start $(date)" >> $L
/home/corey/wksp/dp_venv/bin/python eval/pnp_ibe.py run vary_fresh_nosl 140000 200 16 >> $R/default_nosl.log 2>&1 && echo "default nosl done $(date)" >> $L || echo "default nosl FAILED $(date)" >> $L
