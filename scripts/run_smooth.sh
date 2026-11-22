#!/bin/bash
# smooth edits (user 2026-11-22; pnp_protocol smooth_edits): smoothness measurement on the headline and policy alone, then A (smallest
# good-enough edit), then B (A + persistent fading edit). Headline critic _C100g, fresh seeds, A-E and clutter. After run_c100bs.sh (PID 876035).
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
while kill -0 876035 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export MUJOCO_GL=egl PNP_NOBJ=8 JF_SUFFIX=_C100g
say() { echo "$* $(date)" >> $L; }
TL=t0,t1,t2,t3,t4
say "smooth start"
for arm in policy chunk; do
  PNP_ARM=$arm $PY eval/pnp_smooth.py run sm_fresh_$arm 140000 200 16 >> $R/smooth.log 2>&1 || say "smooth fresh $arm FAILED"
  PNP_ARM=$arm PNP_LAYOUTS=$TL $PY eval/pnp_smooth.py run sm_clut_$arm 140000 200 16 >> $R/smooth.log 2>&1 || say "smooth clut $arm FAILED"
done
say "smooth measurement done"
PNP_ARM=chunk JF_SMOOTH_A=1 $PY eval/pnp_smooth.py run smA_fresh 140000 200 16 >> $R/smooth.log 2>&1 || say "smooth A fresh FAILED"
PNP_ARM=chunk JF_SMOOTH_A=1 PNP_LAYOUTS=$TL $PY eval/pnp_smooth.py run smA_clut 140000 200 16 >> $R/smooth.log 2>&1 || say "smooth A clut FAILED"
say "smooth A done"
PNP_ARM=chunk JF_SMOOTH_A=1 JF_SMOOTH_B=1 $PY eval/pnp_smooth.py run smAB_fresh 140000 200 16 >> $R/smooth.log 2>&1 || say "smooth AB fresh FAILED"
PNP_ARM=chunk JF_SMOOTH_A=1 JF_SMOOTH_B=1 PNP_LAYOUTS=$TL $PY eval/pnp_smooth.py run smAB_clut 140000 200 16 >> $R/smooth.log 2>&1 || say "smooth AB clut FAILED"
say "smooth done"
