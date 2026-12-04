#!/bin/bash
# no-op fix (pnp_protocol in_context_wm_v3 'no-op fix'): arms A (task context) and B (probe context) in parallel, equal steps, then screens
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
D=results/program_b/wm_gso/icwm3g; L=$D/icwm3g.log; mkdir -p $D/armA $D/armB
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "train arms A + B (bias-free injection)"
( ICWM3_CTX=task ICWM3_STEPS=20000 python3 -u eval/wm_icwm3g.py train $D/armA/retrieval_nom.pt > $D/train_A.log 2>&1 || log FAILED trainA ) &
( ICWM3_CTX=probe ICWM3_STEPS=20000 python3 -u eval/wm_icwm3g.py train $D/armB/retrieval_nom.pt > $D/train_B.log 2>&1 || log FAILED trainB ) &
wait; log "training done"
for a in A B; do c=task; [ $a = B ] && c=probe
  ICWM3_CTX=$c python3 eval/wm_icwm3g.py check $D/arm$a/retrieval_nom.pt >> $L 2>&1 || log FAILED check$a
  ICWM3_CTX=$c python3 eval/wm_icwm3g.py evalb $D/eval$a.json $D/arm$a/retrieval_nom.pt >> $L 2>&1 || log FAILED evalb$a
done
log ICWM3G_DONE
