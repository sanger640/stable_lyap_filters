#!/bin/bash
# in-context WM v3 (pnp_protocol in_context_wm_v3): after the box/cylinder recording, train arm A (task-episode context) on the GPU while the
# probe episodes record on the CPU, then refs + evalb (fast offline screen, bars C1 / C2)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
D=results/program_b/wm_gso/icwm3; L=$D/icwm3.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
while ! grep -q RECORD_DONE $SC/icwm3_record.log; do sleep 60; done
cp $SC/icwm3_record.log $D/record.log; log "recording done; train arm A + probes"
( ICWM3_STEPS=20000 python3 -u eval/wm_icwm3.py train $D/retrieval_nom.pt > $D/train_A.log 2>&1 || log FAILED trainA ) & PT=$!
python3 -u eval/icwm_probe.py record 10 > $D/probes.log 2>&1 || log FAILED probes
log "probes done"; wait $PT; log "train A done"
python3 eval/wm_icwm3.py refs $D >> $L 2>&1 || log FAILED refs
python3 eval/wm_icwm3.py evalb $D/evalA.json $D/none_nom.pt $D/none_true.pt $D/retrieval_nom.pt >> $L 2>&1 || log FAILED evalb
log ICWM3_A_DONE
