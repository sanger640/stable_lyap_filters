#!/bin/bash
# waits for the world-model comparison chain (GPU) to finish, then: layout pictures, tote trial (policy alone, then C10g)
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl PNP_VARY=1
C=results/program_b/wm_diag/err_chain.log
until grep -q -E "CHAIN_DONE|FAILED" $C; do sleep 30; done
L=results/pnp/tote_trial.log
python -u eval/pnp_tote.py pictures >> $L 2>&1 || echo "pictures FAILED" >> $L
PNP_ARM=policy timeout 3600 python -u eval/pnp_tote.py run tote_policy_trial 140000 2 16 >> $L 2>&1 || echo "policy arm FAILED" >> $L
PNP_ARM=chunk timeout 7200 python -u eval/pnp_tote.py run tote_c10g_trial 140000 2 6 >> $L 2>&1 || echo "c10g arm FAILED" >> $L
echo "TRIAL DONE" >> $L
