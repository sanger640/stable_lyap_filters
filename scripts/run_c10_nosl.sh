#!/bin/bash
# scaling curve under the new default (user 2026-11-20): N=10 sweep critic without skip-when-lost, A-E and clutter; runs after the re-baseline
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
while kill -0 100952
100955 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
echo "C10 nosl start $(date)" >> $L
JF_SUFFIX=_C10b $PY eval/pnp_ibe.py run vary_fresh_C10b_nosl 140000 200 16 >> $R/noskip.log 2>&1 || echo "C10 nosl A-E FAILED $(date)" >> $L
JF_SUFFIX=_C10b PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C10b_nosl 140000 200 16 >> $R/noskip.log 2>&1 || echo "C10 nosl clutter FAILED $(date)" >> $L
echo "C10 nosl done $(date)" >> $L
