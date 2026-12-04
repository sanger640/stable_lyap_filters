#!/bin/bash
# Site specialisation, TASK-ONLY arm (pnp_protocol site_specialisation.task_only_arm), all 9 site layouts. Waits for MORNING_DONE
# (one GPU job / one eval pool at a time). Per layout: fine-tune on the task episodes only (eval/wm_site_task.py), falls + fit on the
# held split, then the filter arm site_<L>_task on seeds 140000-140099.
# Real: task_chain.sh     Smoke: SMOKE=1 task_chain.sh (CPU, smoke data, 3 steps, 1 seed, tags tsmoke_*)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; SD=$O/site; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
LAYS="${LAYS:-t3 h28 k03 h17 h05 h35 k09 k05 k16}"
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu; L=$SC/task_smoke.log; NS=3; SDATA=$SC/site_smoke3; HELD=bundles; NT=1; PR=2; TG=tsmoke; TO=1800
else
  L=$O/task.log; NS=20000; SDATA=$SD; HELD=held; NT=100; PR=6; TG=site; TO=14400
  while ! grep -q MORNING_DONE $O/morning.log 2>/dev/null; do sleep 60; done
fi
log() { echo "[$(date '+%F %T')] $*" >> $L; }
for LY in $LAYS; do
  M=$SDATA/wm_site_${LY}_task.pt; log "finetune task-only $LY ($NS steps)"
  SITE_LAYOUT=$LY python3 -u -c "
import sys; sys.path.insert(0,'eval'); import wm_site as WS, wm_site_task as WT; from pathlib import Path
WS.OUT = Path('$SDATA'); WT.finetune('$LY', '$M', $NS)" >> $L 2>&1 || log FAILED finetune_task_$LY
  log "site falls + fit $LY $(basename $M)"
  WM_ARCH=v3 python3 eval/wm_d3.py damp $M $SDATA/${LY}_$HELD.npz >> $L 2>&1 || log FAILED task_damp_$LY
  WM_ARCH=v3 python3 eval/wm_d3.py fit $M $SDATA/${LY}_$HELD.npz >> $L 2>&1 || log FAILED task_fit_$LY
done
tier() { case $1 in t*) echo T0;; h*) echo T1;; k*) echo T2;; esac; }
for LY in $LAYS; do
  T=$(tier $LY); PL=ABCDE; [ $T = T0 ] && PL=$LY; log "start ${TG}_${LY}_task"
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g
    env T_TIER=$T T_ONLY=$LY PNP_LAYOUTS=$PL PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$SDATA/wm_site_${LY}_task.pt timeout $TO python3 -u $W/wmt_replay.py ${TG}_${LY}_task 140000 $NT $PR >> $L 2>&1 || log FAILED ${TG}_${LY}_task )
done
log TASK_DONE
