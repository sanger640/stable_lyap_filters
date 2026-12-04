#!/bin/bash
# trimmed Reptile adaptation test (pnp_protocol wm_learner."trimmed test (amendment)")
# Real: trimmed.sh (waits for META_DONE, GPU)   Smoke: SMOKE=1 trimmed.sh (CPU, checkpoint o6687, 3 steps, 1 layout)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 WM_ARCH=v3
O=results/program_b/wm_gso; SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu OMP_NUM_THREADS=8; D=$SC/trimmed_smoke; MS=$O/learner/wm_meta_o6687.pt; NS=3; LAYS="k03"; EPS="10"
else
  D=$O/learner/trimmed; MS=$O/learner/wm_meta.pt; NS=2000; LAYS="t3 h28 k03 h17 h05 h35 k09 k05 k16"; EPS="10 50"
  while ! grep -q "META_DONE" $O/learner/meta.log; do grep -q FAILED $O/learner/meta.log && exit 1; sleep 60; done
fi
mkdir -p $D; L=$D/trimmed.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
ev() { log "falls + fit $2 $(basename $1)"; python3 eval/wm_d3.py damp $1 $O/site/${2}_held.npz >> $L 2>&1 || log FAILED damp; python3 eval/wm_d3.py fit $1 $O/site/${2}_held.npz >> $L 2>&1 || log FAILED fit; }
for LY in $LAYS; do
  ev $MS $LY
  for E in $EPS; do for ST in meta v3; do
    [ $ST = meta ] && M0=$MS || M0=$O/wm_v3.pt; M=$D/ad_${LY}_${ST}_e${E}_s${NS}.pt
    log "adapt $LY from $ST, $E episodes, $NS steps"
    SITE_LAYOUT=$LY python3 -u eval/wm_adapt.py adapt $LY $M0 $M $E $NS >> $L 2>&1 || log FAILED adapt_${LY}_${ST}_$E
    ev $M $LY
  done; done
done
log TRIMMED_DONE
