#!/bin/bash
# v1 closed-loop zeroed-context control (pnp_protocol in_context_wm 'amendment: closed-loop zeroed-context control', 2026-12-03 01:50).
# Waits for the v1 test chain (ICWM_TEST_DONE) and the Stage B recording pool (stageB.log 'recorded' / FAILED / chain gone), then
# 9 layouts x seeds 140000-140099 with icwm_nocontext.pt (tags icwm_<L>_nc), 6 workers, then icwm_an2.py.   usage: icwm_nc.sh <stageB chain PID>
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad; W=$SC/wmi
T=results/program_b/wm_gso/icwm/test; SB=results/program_b/wm_gso/icwm2b/stageB.log; L=$T/nc.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "waiting (v1 test, then Stage B recording)"
while ! grep -q ICWM_TEST_DONE $T/test.log 2>/dev/null; do sleep 120; done
while ! grep -q "recorded\|FAILED" $SB 2>/dev/null && kill -0 $1 2>/dev/null; do sleep 120; done
log "start"
for LY in t3 h28 k03 h17 h05 h35 k09 k05 k16; do
  case $LY in t*) TI=T0;; h*) TI=T1;; k*) TI=T2;; esac; PL=ABCDE; [ $TI = T0 ] && PL=$LY; tag=icwm_${LY}_nc
  log "start $tag"
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk T_WM=1 WM_ARCH=icwm WMI3_MODEL=$T/icwm_nocontext.pt T_TIER=$TI T_ONLY=$LY PNP_LAYOUTS=$PL
    timeout 14400 python3 -u $W/wmt_icwm_replay.py $tag 140000 100 6 >> $L 2>&1 || log FAILED $tag )
done
python3 $W/icwm_an2.py icwm $T/icwm_test_nc.json > /dev/null 2>> $L || log FAILED analysis
log NC_DONE
