#!/bin/bash
# From-scratch contact run (pnp_protocol state_filter_v2.wm_gso.contact_features 'from-scratch run'). Waits for CUDA (driver / library
# mismatch after the 2026-12-04 06:15 unattended upgrade needs a reboot), trains v1's recipe + contact features (279,932 steps,
# checkpoints every 69,983), and fits each checkpoint context-zeroed on CPU as it appears (fit_s<step>.json; final fit_sfinal.json).
# Start after the reboot: cd ~/wksp/stable_lyap_filters && nohup bash results/program_b/wm_gso/icwm_contact/run.sh > /dev/null 2>&1 &
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 PYTHONWARNINGS=ignore
D=${ICC_DIR:-results/program_b/wm_gso/icwm_contact}; L=$D/run.log; N=${ICC_STEPS:-279932}; E=${ICC_EVERY:-69983}
log() { echo "[$(date '+%F %T')] $*" >> $L; }
grep -q "TRAIN_START" $L 2>/dev/null && { log "already started once; not restarting (delete run.log lines to rerun)"; exit 0; }
log "waiting for CUDA"
[ -n "$ICC_SKIP_CUDA" ] || for i in $(seq 1 720); do python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null && break; sleep 60; done
[ -n "$ICC_SKIP_CUDA" ] || python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { log "FAILED no CUDA after 12 h"; exit 1; }
log "TRAIN_START"
( python3 -u eval/wm_icwm_contact.py train $D/wm.pt $N $E > $D/train.log 2>&1 || log "FAILED train" ) &
TP=$!
for S in $E $((2*E)) $((3*E)) final; do
  f=$D/wm_s$S.pt; [ $S = final ] && f=$D/wm.pt
  while [ ! -f $f ] && kill -0 $TP 2>/dev/null; do sleep 120; done
  [ -f $f ] || { log "FAILED no checkpoint $S"; exit 1; }
  sleep 30; OMP_NUM_THREADS=8 timeout 7200 python3 eval/wm_icwm_contact.py fit $f $D/fit_s$S.json > $D/fit_s$S.log 2>&1 || log "FAILED fit $S"
  log "FIT $S $(tail -n 1 $D/fit_s$S.log | cut -c1-400)"
done
wait; log CONTACT_SCRATCH_DONE
