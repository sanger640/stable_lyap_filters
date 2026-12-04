#!/bin/bash
# In-context world model test (pnp_protocol state_filter_v2.wm_gso.in_context_wm "test" + "bars"). Waits for ICWM_TRAIN_DONE.
# 1 bake: per site layout, context from the first 10 / 50 / 180 recorded task episodes (<L>_play.npz) -> icwm/test/icwm_<L>_e<n>.pt; + codes-zeroed model
# 2 offline (GPU, training finished): fit + falls test of each baked model on <L>_held.npz
# 3 filter arms (CPU, 6 workers, one pool): 9 layouts x seeds 140000-140099, context 10, then 180, then 50; analysis after each block
# Real: icwm_test.sh     Smoke: SMOKE=1 icwm_test.sh (smoke checkpoint, CPU, layouts t3 h28 k03, 1 episode, tags icwmsmk_*)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; SD=$O/site; SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad; W=$SC/wmi
if [ "${SMOKE:-0}" = 1 ]; then
  M=$SC/icwm_train_smoke/wm_icwm.pt; T=$SC/icwm_test_smoke; LAYS="t3 h28 k03"; NT=1; PR=1; TG=icwmsmk; TO=1800; export WM_DEV=cpu OMP_NUM_THREADS=4
else
  M=$O/icwm/wm_icwm.pt; T=$O/icwm/test; LAYS="t3 h28 k03 h17 h05 h35 k09 k05 k16"; NT=100; PR=6; TG=icwm; TO=14400
  while ! grep -q ICWM_TRAIN_DONE $O/icwm/train.log 2>/dev/null; do grep -q FAILED $O/icwm/train.log 2>/dev/null && exit 1; sleep 60; done
fi
mkdir -p $T; L=$T/test.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
tier() { case $1 in t*) echo T0;; h*) echo T1;; k*) echo T2;; esac; }
log "start model $M"
# 1 bake (CPU, seconds each)
WM_ARCH=icwm python3 eval/wm_icwm_bake.py nocontext $M $T/icwm_nocontext.pt >> $L 2>&1 || log FAILED bake_nocontext
for LY in $LAYS; do for N in 10 50 180; do
  WM_ARCH=icwm python3 eval/wm_icwm_bake.py bake $M $SD/${LY}_play.npz $N $T/icwm_${LY}_e$N.pt >> $L 2>&1 || log FAILED bake_${LY}_$N
done; done
# 2 offline on each layout's held-out site windows
for LY in $LAYS; do
  HELD=$SD/${LY}_held.npz
  for B in $T/icwm_${LY}_e10.pt $T/icwm_${LY}_e50.pt $T/icwm_${LY}_e180.pt $T/icwm_nocontext.pt; do
    log "offline $LY $(basename $B)"
    WM_ARCH=icwm python3 eval/wm_icwm_bake.py damp $B $HELD >> $L 2>&1 || log FAILED damp_${LY}_$(basename $B)
    WM_ARCH=icwm python3 eval/wm_icwm_bake.py fit $B $HELD >> $L 2>&1 || log FAILED fit_${LY}_$(basename $B)
  done
done
log OFFLINE_DONE
# 3 filter arms
for N in 10 180; do                 # 50-episode arm dropped (user 2026-12-02: the context is always 64 transitions)
  for LY in $LAYS; do
    TI=$(tier $LY); PL=ABCDE; [ $TI = T0 ] && PL=$LY; tag=${TG}_${LY}_e$N
    log "start $tag"
    ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk T_WM=1 WM_ARCH=icwm WMI3_MODEL=$T/icwm_${LY}_e$N.pt T_TIER=$TI T_ONLY=$LY PNP_LAYOUTS=$PL
      timeout $TO python3 -u $W/wmt_icwm_replay.py $tag 140000 $NT $PR >> $L 2>&1 || log FAILED $tag )
  done
  python3 $W/icwm_an.py $TG $T/icwm_test.json > /dev/null 2>> $L || log FAILED analysis_e$N
  log "BLOCK_DONE e$N"
done
log ICWM_TEST_DONE
