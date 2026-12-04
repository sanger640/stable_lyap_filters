#!/bin/bash
# point graph, longer training with the stop rule (user 2026-11-30), then the race tests on the final checkpoint
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
D=results/program_b/wm_gso/d4; mkdir -p $D; L=$D/d4_pg.log; F=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/fitdiag
echo "[$(date '+%F %T')] start" >> $L
WM_ARCH=pg python3 eval/wm_d3.py train_ck $D/wm_pg_long.pt 153654 results/program_b/wm_gso/bundles500k.npz results/program_b/wm_gso/d3/wm_pg.pt 38414 >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
bash $F/d4_tests.sh $D/wm_pg_long.pt $L
echo D4_DONE >> $L
