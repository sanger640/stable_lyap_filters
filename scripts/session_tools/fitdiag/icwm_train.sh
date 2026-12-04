#!/bin/bash
# in-context world model training (pnp_protocol state_filter_v2.wm_gso.in_context_wm): waits for the recording and the trimmed Reptile test
# (one GPU job at a time), probes 200 steps, steps = v3's training time (16,796 s) / probe s-per-step, 4 checkpoints.
# Real: icwm_train.sh    Smoke: SMOKE=1 icwm_train.sh (CPU, 12 scenes, no wait)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1
O=results/program_b/wm_gso; SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu OMP_NUM_THREADS=8 ICWM_MAXSC=12; D=$SC/icwm_train_smoke; NP=4; BUDGET=6
else
  D=$O/icwm; NP=200; BUDGET=16796
  while ! grep -q ICWM_RECORD_DONE $O/icwm/record.log; do grep -q FAILED $O/icwm/record.log && exit 1; sleep 60; done
  while ! grep -q TRIMMED_DONE $O/learner/trimmed/trimmed.log 2>/dev/null; do sleep 60; done
fi
mkdir -p $D; L=$D/train.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "probe $NP steps"
python3 -u eval/wm_icwm.py train $D/icwm_probe.pt $NP >> $L 2>&1 || { log FAILED probe; exit 1; }
W=$(grep "^saved .*icwm_probe" $L | tail -1 | awk '{print int($NF)}'); [ -n "$W" ] && [ "$W" -gt 0 ] || W=1
STEPS=$(( BUDGET * NP / W )); [ "$STEPS" -lt 4 ] && STEPS=4; EVERY=$(( STEPS / 4 ))
log "probe wall_s $W for $NP steps -> $STEPS steps (budget $BUDGET s), checkpoint every $EVERY"; rm -f $D/icwm_probe.pt
python3 -u eval/wm_icwm.py train $D/wm_icwm.pt $STEPS $EVERY >> $L 2>&1 || { log FAILED train; exit 1; }
log ICWM_TRAIN_DONE
