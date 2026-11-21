#!/bin/bash
# BC step 3 (pre-registered results/pnp/pnp_protocol.json bc_policy.step3): the RSS headline filter (_C100b critic, no skip) protecting the
# learned BC policy zero-shot, paired vs BC alone on the fresh seeds. One 16-worker pool at a time; starts after the resume chain (PID 278638).
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
while kill -0 278638 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export MUJOCO_GL=egl PNP_NOBJ=8 PNP_BC=results/pnp/bc/bc_v1.pt
echo "bc filter start $(date)" >> $L
PNP_ARM=policy $PY eval/pnp_bc.py run bc_fresh_policy 140000 200 16 >> $R/bc_filter.log 2>&1 || echo "bc fresh policy FAILED $(date)" >> $L
PNP_ARM=policy PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_bc.py run bc_clut_policy 140000 200 16 >> $R/bc_filter.log 2>&1 || echo "bc clut policy FAILED $(date)" >> $L
PNP_ARM=chunk JF_SUFFIX=_C100b $PY eval/pnp_bc.py run bc_fresh_C100b 140000 200 16 >> $R/bc_filter.log 2>&1 || echo "bc fresh C100b FAILED $(date)" >> $L
PNP_ARM=chunk JF_SUFFIX=_C100b PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/pnp_bc.py run bc_clut_C100b 140000 200 16 >> $R/bc_filter.log 2>&1 || echo "bc clut C100b FAILED $(date)" >> $L
echo "bc filter done $(date)" >> $L
