#!/bin/bash
# waits for the full tote run to finish (machine to itself), then world-model round 2
cd /home/corey/wksp/stable_lyap_filters
until grep -q "FULL DONE" results/pnp/tote_full.log 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/round2_chain.log
PNP_VARY=1 GP_STOP_AT_FAIL=1 WME_SEED0=110022 WME_TAG=2 python3 eval/wm_err.py cands 8 > $L 2>&1 || { echo CANDS_FAILED >> $L; exit 1; }
python3 eval/wm_err.py select2 >> $L 2>&1 || { echo SELECT_FAILED >> $L; exit 1; }
for A in err12 err8k; do
  WMO_DATA=results/program_b/wm_diag/$A.npz WMO_ADD=1 WMO_OUT=results/program_b/wm_diag/wm_$A.pt python3 eval/wm_shape.py train 20000 >> $L 2>&1 || { echo TRAIN_${A}_FAILED >> $L; exit 1; }
done
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json
for A in err12 err8k; do
  python3 eval/wm_shape.py gate results/program_b/wm_diag/wm_$A.pt >> $L 2>&1 && cp $G results/program_b/wm_diag/gate_wm_$A.json
done
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup.json $G
WMDIAG_TAG=_round2 WME_TAG=_round2 WME_ARMS=err,err12,err8k python3 eval/wm_err.py cmp >> $L 2>&1 || { echo CMP_FAILED >> $L; exit 1; }
echo CHAIN_DONE >> $L
