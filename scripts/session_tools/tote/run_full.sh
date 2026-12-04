#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl PNP_VARY=1
L=results/pnp/tote_full.log
PNP_ARM=policy timeout 7200 python -u eval/pnp_tote.py run tote_policy_fresh 190000 33 16 >> $L 2>&1 || echo "policy arm FAILED" >> $L
PNP_ARM=chunk timeout 28800 python -u eval/pnp_tote.py run tote_c10g_fresh 190000 33 6 >> $L 2>&1 || echo "c10g arm FAILED" >> $L
echo "FULL DONE" >> $L
