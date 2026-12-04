#!/bin/bash
# after round 3: moving-hand data -> select -> train -> gate -> cmp -> filter trials
cd /home/corey/wksp/stable_lyap_filters
until grep -q "CHAIN_DONE\|FAILED" results/program_b/wm_diag/round3_chain.log; do sleep 60; done
grep -q "CHAIN_DONE" results/program_b/wm_diag/round3_chain.log || exit 1
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/move_chain.log; : > $L; D=results/program_b/wm_diag
GP_STOP_AT_FAIL=1 python3 eval/wm_move.py cands 8 >> $L 2>&1 || { echo CANDS_FAILED >> $L; exit 1; }
python3 eval/wm_move.py select >> $L 2>&1 || { echo SELECT_FAILED >> $L; exit 1; }
WMO_DATA=$D/err123m.npz WMO_ADD=1 WMO_NEW=128 WMO_OUT=$D/wm_err123m.pt python3 eval/wm_shape.py train 80000 >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup_m.json
python3 eval/wm_shape.py gate $D/wm_err123m.pt >> $L 2>&1 && cp $G $D/gate_wm_err123m.json
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup_m.json $G
WME_TAG=_move WME_ARMS=err12s,err123s,err123m WME_FITS=err,err123,err123m python3 eval/wm_move.py cmp >> $L 2>&1 || echo CMP_FAILED >> $L
echo WM_DONE >> $L
WMI_MODEL=$D/wm_err123m.pt timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_run.py wmi_trial_err123m 140000 12 6 >> $L 2>&1 || echo "TRIAL_FAILED" >> $L
WMI_MODEL=$D/wm_err123m.pt PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_run.py wmi_trialclut_err123m 140000 12 6 >> $L 2>&1 || echo "TRIALCLUT_FAILED" >> $L
echo CHAIN_DONE >> $L
