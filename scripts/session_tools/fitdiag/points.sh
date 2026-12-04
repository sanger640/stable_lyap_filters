#!/bin/bash
# surface points (pnp_protocol wm_gso.surface_points): after the multi-draw screen frees the GPU slot, 4 arms one at a time, fit after each
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 PYTHONWARNINGS=ignore
D=results/program_b/wm_gso/points_wm; L=$D/points.log; mkdir -p $D
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "waiting for ICWM4 training to finish"
while ! grep -q "training\|ICWM4_DONE\|FAILED" results/program_b/wm_gso/icwm4/icwm4.log && ! grep -q "^saved" results/program_b/wm_gso/icwm4/train_A.log 2>/dev/null; do sleep 60; done
WM_DEV=cpu OMP_NUM_THREADS=8 python3 eval/wm_points.py fit ctrl start $D/fit_start.json >> $L 2>&1
for A in pts ctrl ptsphys shuf; do
  log "train $A"
  python3 -u eval/wm_points.py train $A $D/$A.pt 20000 > $D/train_$A.log 2>&1 || { log FAILED train$A; continue; }
  WM_DEV=cpu OMP_NUM_THREADS=8 python3 eval/wm_points.py fit $A $D/$A.pt $D/fit_$A.json >> $L 2>&1 || log FAILED fit$A
  log "ARM_DONE $A"
done
log POINTS_DONE
