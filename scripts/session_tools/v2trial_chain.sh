#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
until grep -q "CHAIN_DONE\|FAILED" results/program_b/wm_gso/gso_chain.log; do sleep 60; done
grep -q "CHAIN_DONE" results/program_b/wm_gso/gso_chain.log || exit 1
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso/wm_v2.pt
L=results/program_b/wm_gso/v2trial.log; : > $L
timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi2_replay.py wmi2_replay_v2 140000 12 6 >> $L 2>&1 || echo "AE_FAILED" >> $L
PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi2_replay.py wmi2_replayclut_v2 140000 12 6 >> $L 2>&1 || echo "CLUT_FAILED" >> $L
echo TRIAL_DONE >> $L
