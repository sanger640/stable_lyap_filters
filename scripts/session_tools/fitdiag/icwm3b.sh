#!/bin/bash
# in-context WM v3 arm B (probe context): after arm A's chain, train with ICWM3_CTX=probe (same steps), evalb with probe contexts
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl ICWM3_CTX=probe
D=results/program_b/wm_gso/icwm3; L=$D/icwm3.log; mkdir -p $D/armB
log() { echo "[$(date '+%F %T')] $*" >> $L; }
while ! grep -q "ICWM3_A_DONE\|FAILED" $L 2>/dev/null; do sleep 60; done
grep -q FAILED $L && { log "arm B not started (A chain failed)"; exit 1; }
log "train arm B (probe context)"
ICWM3_STEPS=20000 python3 -u eval/wm_icwm3.py train $D/armB/retrieval_nom.pt > $D/train_B.log 2>&1 || { log FAILED trainB; exit 1; }
python3 eval/wm_icwm3.py evalb $D/evalB.json $D/armB/retrieval_nom.pt >> $L 2>&1 || log FAILED evalbB
log ICWM3_B_DONE
