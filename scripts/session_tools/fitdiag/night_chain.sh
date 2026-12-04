#!/bin/bash
# Overnight chain (2026-12-01): end-state tests (pnp_protocol end_state_loss) + site specialisation GPU part and specialised arms
# (site_specialisation) + end-state T1 / T2 (generalisation tiers). Waits for the end-state training (TRAIN_RC) and site_cpu.sh.
# Real: night_chain.sh      Smoke: SMOKE=1 night_chain.sh (CPU, tiny data, 1 seed, tags nightsmoke_*)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; E=$O/endloss; SD=$O/site; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu; L=$SC/night_smoke.log; EM=$SC/fitdiag/smoke_end/wm_end.pt; FIT=$SC/fitdiag/tiny.npz; DMP=$FIT; EP="140000 1 1"
  NS=3; SDATA=$SC/site_smoke2; SOUT=$SC/site_smoke2; HELD=bundles; NT=1; PR=2; N1=1; N2=1; TG=nightsmoke; TO=1800; export T_NLAY=1
else
  L=$O/night.log; EM=$E/wm_end.pt; FIT="$O/held.npz $O/val.npz $O/trainsub3k.npz"; DMP="$O/trainsub3k.npz $O/val.npz $O/held.npz"; EP="140000 12 6"
  NS=20000; SDATA=$SD; SOUT=$SD; HELD=held; NT=100; PR=6; N1=4; N2=15; TG=night; TO=14400
  while ! grep -q TRAIN_RC $E/train.log; do sleep 60; done
  grep -q "TRAIN_RC 0" $E/train.log || { echo "END_TRAIN_FAILED $(tail -1 $E/train.log)" >> $L; exit 1; }
fi
log() { echo "[$(date '+%F %T')] $*" >> $L; }
EMA=$EM
# 1 GPU: end-state model fit + falls test
log "end-state fit + falls test $EM"
WM_ARCH=v3 python3 eval/wm_d3.py fit $EM $FIT >> $L 2>&1 || log FAILED end_fit
WM_ARCH=v3 python3 eval/wm_d3.py damp $EM $DMP >> $L 2>&1 || log FAILED end_damp
# 2 GPU: site fine-tunes + falls test / fit on each layout's held-out site windows (v3 vs specialised)
for LY in t3 h28 k03; do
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
[ "${SMOKE:-0}" = 1 ] || while ! grep -q SITE_CPU_DONE $SD/site_cpu.log 2>/dev/null; do sleep 60; done
# 3 CPU: end-state T0 replays (as arch_race)
( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk WM_ARCH=v3 WMI3_MODEL=$EMA
  log "end-state T0 replays"
  timeout $TO python3 -u $W/wmd3_replay.py ${TG}_replay_end $EP >> $L 2>&1 || log FAILED end_AE
  PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout $TO python3 -u $W/wmd3_replay.py ${TG}_replayclut_end $EP >> $L 2>&1 || log FAILED end_clut )
# 4 CPU: specialised arms on the site test seeds
tier() { case $1 in t*) echo T0;; h*) echo T1;; k*) echo T2;; esac; }
arm() { local tag=$1 t=$2 n=$3; shift 3; log "start $tag"
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g
    env T_TIER=$t "$@" timeout $TO python3 -u $W/wmt_replay.py $tag 140000 $n $PR >> $L 2>&1 || log FAILED $tag ); }
for LY in t3 h28 k03; do
  T=$(tier $LY); PL=ABCDE; [ $T = T0 ] && PL=$LY
  ( unset T_NLAY; arm ${TG/night/site}_${LY}_spec $T $NT T_ONLY=$LY PNP_LAYOUTS=$PL PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$SOUT/wm_site_$LY.pt )
done
# 5 CPU: end-state model on T1 / T2 (generalisation tiers, 4 workers: memory)
PR=4
arm ${TG/night/gt}_T1_end T1 $N1 PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$EMA
arm ${TG/night/gt}_T2_end T2 $N2 PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$EMA
log NIGHT_DONE
