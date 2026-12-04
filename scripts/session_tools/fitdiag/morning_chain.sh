#!/bin/bash
# Site specialisation EXTENSION, GPU + specialised arms (pnp_protocol site_specialisation.extension_6_layouts). Waits for NIGHT_DONE
# (one GPU job / one eval pool at a time) and SITE_CPU2_DONE. Same steps as night_chain.sh stage 2 + 4, six more layouts.
# Real: morning_chain.sh     Smoke: SMOKE=1 morning_chain.sh (CPU, smoke data, 3 steps, 1 seed, tags msmoke_*)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; SD=$O/site; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
LAYS="${LAYS:-h17 h05 h35 k09 k05 k16}"
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu; L=$SC/morning_smoke.log; NS=3; SDATA=$SC/site_smoke3; SOUT=$SC/site_smoke3; HELD=bundles; NT=1; PR=2; TG=msmoke; TO=1800
else
  L=$O/morning.log; NS=20000; SDATA=$SD; SOUT=$SD; HELD=held; NT=100; PR=6; TG=site; TO=14400
  while ! grep -q NIGHT_DONE $O/night.log 2>/dev/null; do sleep 60; done
  while ! grep -q SITE_CPU2_DONE $SD/site_cpu2.log 2>/dev/null; do sleep 60; done
fi
log() { echo "[$(date '+%F %T')] $*" >> $L; }
for LY in $LAYS; do
  log "finetune $LY ($NS steps)"
  SITE_LAYOUT=$LY python3 -u -c "
import sys; sys.path.insert(0,'eval'); import wm_site as WS; from pathlib import Path
WS.OUT = Path('$SDATA'); WS.finetune('$LY', '$SOUT/wm_site_$LY.pt', $NS)" >> $L 2>&1 || log FAILED finetune_$LY
  for M in $O/wm_v3.pt $SOUT/wm_site_$LY.pt; do
    log "site falls + fit $LY $(basename $M)"
    WM_ARCH=v3 python3 eval/wm_d3.py damp $M $SDATA/${LY}_$HELD.npz >> $L 2>&1 || log FAILED site_damp_$LY
    WM_ARCH=v3 python3 eval/wm_d3.py fit $M $SDATA/${LY}_$HELD.npz >> $L 2>&1 || log FAILED site_fit_$LY
  done
done
tier() { case $1 in t*) echo T0;; h*) echo T1;; k*) echo T2;; esac; }
for LY in $LAYS; do
  T=$(tier $LY); PL=ABCDE; [ $T = T0 ] && PL=$LY; log "start ${TG}_${LY}_spec"
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g
    env T_TIER=$T T_ONLY=$LY PNP_LAYOUTS=$PL PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$SOUT/wm_site_$LY.pt timeout $TO python3 -u $W/wmt_replay.py ${TG}_${LY}_spec 140000 $NT $PR >> $L 2>&1 || log FAILED ${TG}_${LY}_spec )
done
log MORNING_DONE
