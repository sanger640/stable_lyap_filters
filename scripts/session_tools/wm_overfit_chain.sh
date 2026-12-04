#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/overfit_chain.log
python3 eval/wm_overfit.py train 20000 > $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
WMDIAG_TAG=_overfit python3 eval/wm_diag.py analyse >> $L 2>&1 || { echo ANALYSE_FAILED >> $L; exit 1; }
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json
python3 - >> $L 2>&1 <<'PY'
import sys; sys.argv=['x']; sys.path.insert(0,'eval')
import wm_imag as WI, shutil
WI.gate('results/program_b/wm_diag/wm_overfit.pt')
shutil.copy(WI.DATA/'gate.json','results/program_b/wm_diag/gate_wm_overfit.json')
PY
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json $G
echo CHAIN_DONE >> $L
