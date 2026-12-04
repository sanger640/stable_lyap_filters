#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/shape_chain.log
python3 eval/wm_shape.py record 80 6 > $L 2>&1 || { echo RECORD_FAILED >> $L; exit 1; }
WMO_DATA=results/program_b/wm_diag/shape.npz WMO_ADD=1 WMO_OUT=results/program_b/wm_diag/wm_shape.pt python3 eval/wm_shape.py train 20000 >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
WMDIAG_TAG=_shape python3 eval/wm_shape.py analyse >> $L 2>&1 || { echo ANALYSE_FAILED >> $L; exit 1; }
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json
python3 eval/wm_shape.py gate results/program_b/wm_diag/wm_shape.pt >> $L 2>&1 && cp $G results/program_b/wm_diag/gate_wm_shape.json
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json $G
echo CHAIN_DONE >> $L
