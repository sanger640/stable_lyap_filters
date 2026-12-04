#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; L=$O/gso_chain.log; : > $L
python3 eval/wm_gso.py bundles 50000 16 train 1 $O/bundles50k.npz >> $L 2>&1 || { echo BUNDLES_FAILED >> $L; exit 1; }
python3 eval/wm_gso.py bundles 3000 16 held_out 2 $O/held.npz >> $L 2>&1 || { echo HELD_FAILED >> $L; exit 1; }
python3 eval/wm_gso.py bundles 3000 16 train 3 $O/val.npz >> $L 2>&1 || { echo VAL_FAILED >> $L; exit 1; }
echo DATA_DONE >> $L
python3 eval/wm_v2.py train $O/wm_v2.pt 80000 $O/bundles50k.npz >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
python3 eval/wm_v2.py fit $O/wm_v2.pt $O/held.npz $O/val.npz >> $L 2>&1 || { echo FIT_FAILED >> $L; exit 1; }
echo CHAIN_DONE >> $L
