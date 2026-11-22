#!/bin/bash
# eval-only follow-ups of the full E test (pnp_protocol c100g_followups): BC protected by _C100g, then the training-length curve on A-E
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
source scripts/best_filter_env.sh; export MUJOCO_GL=egl PNP_NOBJ=8 PNP_ARM=chunk
say() { echo "$* $(date)" >> $L; }
say "C100g followups start"
PNP_BC=results/pnp/bc/bc_v1.pt JF_SUFFIX=_C100g $PY eval/pnp_bc.py run bc_fresh_C100g 140000 200 16 >> $R/c100g_fu.log 2>&1 || say "bc fresh C100g FAILED"
PNP_BC=results/pnp/bc/bc_v1.pt JF_SUFFIX=_C100g PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_bc.py run bc_clut_C100g 140000 200 16 >> $R/c100g_fu.log 2>&1 || say "bc clut C100g FAILED"
say "C100g BC done"
for u in 20000 50000 100000; do
  JF_SUFFIX=_C100g_u$u $PY eval/pnp_ibe.py run vary_fresh_C100g_u$u 140000 200 16 >> $R/c100g_fu.log 2>&1 || say "C100g u$u FAILED"
done
say "C100g followups done"
