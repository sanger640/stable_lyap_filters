#!/bin/bash
# several hidden draws per layout (pnp_protocol in_context_wm_v3 'several draws per layout'): record, train arm A (wm_icwm3g), check, screen,
# training-scene screen
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore ICWM3_CTX=task
D=results/program_b/wm_gso/icwm4; L=$D/icwm4.log; mkdir -p $D
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "record d1-d3 (d0 reused)"
python3 -u eval/icwm_scenes_rand4.py record 20 16 > $D/record.log 2>&1 || { log FAILED record; exit 1; }
log "recorded $(ls $D/scenes/*.npz | wc -l) scenes; train"
export ICWM2B_SC=$D/scenes
ICWM3_STEPS=20000 python3 -u eval/wm_icwm3g.py train $D/armA/retrieval_nom.pt > $D/train_A.log 2>&1 || { log FAILED train; exit 1; }
python3 eval/wm_icwm3g.py check $D/armA/retrieval_nom.pt >> $L 2>&1 || log FAILED check
python3 eval/wm_icwm3g.py evalb $D/evalA.json $D/armA/retrieval_nom.pt >> $L 2>&1 || log FAILED evalb
python3 /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/fitdiag/g_trainscenes.py $D/evalA_train20.json $D/armA/retrieval_nom.pt >> $L 2>&1 || log FAILED trainscreen
log ICWM4_DONE
