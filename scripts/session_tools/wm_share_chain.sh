#!/bin/bash
# bigger_share: 128 new windows per batch + 40000 steps on both round-2 data sets, then gates + comparison
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/share_chain.log
: > $L
for A in err12 err8k; do
  WMO_DATA=results/program_b/wm_diag/$A.npz WMO_ADD=1 WMO_NEW=128 WMO_OUT=results/program_b/wm_diag/wm_${A}s.pt python3 eval/wm_shape.py train 40000 >> $L 2>&1 || { echo TRAIN_${A}_FAILED >> $L; exit 1; }
done
G=results/program_b/wm_play/gate.json; cp $G /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup_share.json
for A in err12s err8ks; do
  python3 eval/wm_shape.py gate results/program_b/wm_diag/wm_$A.pt >> $L 2>&1 && cp $G results/program_b/wm_diag/gate_wm_$A.json
done
cp /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/gate_wm_play_backup_share.json $G
WMDIAG_TAG=_share WME_TAG=_share WME_ARMS=err,err12,err8k,err12s,err8ks WME_FITS=err,err12,err8k python3 eval/wm_err.py cmp >> $L 2>&1 || { echo CMP_FAILED >> $L; exit 1; }
echo CHAIN_DONE >> $L
