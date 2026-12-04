#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/lean_chain.log
PNP_LAYOUTS=@layouts_clutter:10 python3 eval/wm_lean.py record 400 8 > $L 2>&1 || { echo RECORD_FAILED >> $L; exit 1; }
WMO_DATA=results/program_b/wm_diag/lean.npz WMO_ADD=1 WMO_OUT=results/program_b/wm_diag/wm_lean.pt python3 eval/wm_overfit.py train 20000 >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
WMDIAG_TAG=_lean python3 eval/wm_diag.py analyse >> $L 2>&1 || { echo ANALYSE_FAILED >> $L; exit 1; }
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json
python3 eval/wm_imag.py gate results/program_b/wm_diag/wm_lean.pt >> $L 2>&1 && cp results/program_b/wm_play/gate.json results/program_b/wm_diag/gate_wm_lean.json
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json $G
echo CHAIN_DONE >> $L
