cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl
L=results/pnp/shelf_trial.log
PNP_ARM=policy timeout 3600 python -u eval/pnp_shelf.py run shelf_policy_trial 140000 2 16 >> $L 2>&1 || echo "policy arm FAILED" >> $L
PNP_ARM=chunk timeout 7200 python -u eval/pnp_shelf.py run shelf_c10g_trial 140000 2 16 >> $L 2>&1 || echo "c10g arm FAILED" >> $L
echo "TRIAL DONE" >> $L
