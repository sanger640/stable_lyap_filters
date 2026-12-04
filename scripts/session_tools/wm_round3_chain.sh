#!/bin/bash
# 2026-11-28: filter trials with wm_err12s (+ launcher check), round 3 (cands3 -> select3 -> train -> gate -> cmp), filter trials with wm_err123s
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/round3_chain.log; : > $L
D=results/program_b/wm_diag
trial() {  # model tag
  WMI_MODEL=$1 timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_run.py wmi_trial_$2 140000 12 6 >> $L 2>&1 || echo "TRIAL_$2_FAILED" >> $L
  WMI_MODEL=$1 PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_run.py wmi_trialclut_$2 140000 12 6 >> $L 2>&1 || echo "TRIALCLUT_$2_FAILED" >> $L
  echo "TRIALS_$2_DONE" >> $L
}
WMI_MODEL=results/program_b/wm_play/wm_c10g.pt timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_run.py wmi_trial_c10gchk 140000 12 6 >> $L 2>&1 || echo "TRIAL_CHK_FAILED" >> $L
echo CHK_DONE >> $L
trial $D/wm_err12s.pt err12s
PNP_VARY=1 GP_STOP_AT_FAIL=1 WME_SEED0=110044 WME_TAG=3 python3 eval/wm_err.py cands 8 >> $L 2>&1 || { echo CANDS_FAILED >> $L; exit 1; }
python3 eval/wm_err.py select3 >> $L 2>&1 || { echo SELECT_FAILED >> $L; exit 1; }
WMO_DATA=$D/err123.npz WMO_ADD=1 WMO_NEW=128 WMO_OUT=$D/wm_err123s.pt python3 eval/wm_shape.py train 60000 >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup_r3.json
python3 eval/wm_shape.py gate $D/wm_err123s.pt >> $L 2>&1 && cp $G $D/gate_wm_err123s.json
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup_r3.json $G
WMDIAG_TAG=_round3 WME_TAG=_round3 WME_ARMS=err,err12s,err123s WME_FITS=err,err12,err123 python3 eval/wm_err.py cmp >> $L 2>&1 || { echo CMP_FAILED >> $L; exit 1; }
echo WM_DONE >> $L
trial $D/wm_err123s.pt err123s
echo CHAIN_DONE >> $L
