#!/bin/bash
# plain-model control (pnp_protocol in_context_wm 'plain-model control', 2026-12-03): train v3 on v1's 1,000 scenes with no context branch,
# equal steps to v1 (279,932), then the closed-loop test exactly as the context-zeroed arm (tags icwm_<L>_pl), then icwm_an3.py.
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad; W=$SC/wmi
D=results/program_b/wm_gso/icwm_plain; T=results/program_b/wm_gso/icwm/test; mkdir -p $D; L=$D/plain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "train start"
python3 -u eval/wm_icwm_plain.py train $D/wm_plain.pt 279932 69983 >> $D/train.log 2>&1 || { log FAILED train; exit 1; }
WM_ARCH=icwm python3 eval/wm_icwm_bake.py nocontext $D/wm_plain.pt $D/plain_nocontext.pt >> $L 2>&1 || { log FAILED convert; exit 1; }
log "train done, filter test start"
for LY in t3 h28 k03 h17 h05 h35 k09 k05 k16; do
  case $LY in t*) TI=T0;; h*) TI=T1;; k*) TI=T2;; esac; PL=ABCDE; [ $TI = T0 ] && PL=$LY; tag=icwm_${LY}_pl
  log "start $tag"
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk T_WM=1 WM_ARCH=icwm WMI3_MODEL=$D/plain_nocontext.pt T_TIER=$TI T_ONLY=$LY PNP_LAYOUTS=$PL
    timeout 14400 python3 -u $W/wmt_icwm_replay.py $tag 140000 100 6 >> $L 2>&1 || log FAILED $tag )
done
python3 $W/icwm_an3.py icwm $D/plain_test.json > /dev/null 2>> $L || log FAILED analysis
log PLAIN_DONE
