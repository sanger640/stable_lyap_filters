#!/bin/bash
# contact features (pnp_protocol wm_gso.contact_features): contact then contact_shuf, fit after each
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 PYTHONWARNINGS=ignore
D=results/program_b/wm_gso/points_wm; L=$D/contact.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
for A in contact contact_shuf; do
  log "train $A"
  python3 -u eval/wm_points.py train $A $D/$A.pt 20000 > $D/train_$A.log 2>&1 || { log FAILED train$A; continue; }
  WM_DEV=cpu OMP_NUM_THREADS=8 python3 eval/wm_points.py fit $A $D/$A.pt $D/fit_$A.json >> $L 2>&1 || log FAILED fit$A
  log "ARM_DONE $A"
done
log CONTACT_DONE
