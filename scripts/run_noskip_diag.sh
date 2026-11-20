#!/bin/bash
# diagnostic (user 2026-11-20): sweep critics N=30 / N=100 without skip-when-lost, on A-E and the clutter test set
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
source scripts/best_filter_env.sh; unset JF_SKIP_LOST; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
say() { echo "$* $(date)" >> $L; }
say "noskip diag start"
for N in 30 100; do
  JF_SUFFIX=_C${N}b $PY eval/pnp_ibe.py run vary_fresh_C${N}b_nosl 140000 200 16 >> $R/noskip.log 2>&1 || say "noskip N=$N A-E FAILED"
  JF_SUFFIX=_C${N}b PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_ibe.py run vary_clut_C${N}b_nosl 140000 200 16 >> $R/noskip.log 2>&1 || say "noskip N=$N clutter FAILED"
  say "noskip N=$N done"
done
say "noskip diag done"
