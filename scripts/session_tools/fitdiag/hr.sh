#!/bin/bash
# diagnostic 1 (pnp_protocol in_context_wm 'diagnostic 1: site headroom of the general model', 2026-12-03): fine-tune the context-zeroed v1
# (folded into v3 format) on each site layout, task-only and task + near misses (wm_adapt, 180 episodes, 20,000 steps), two streams in
# parallel next to the plain training; then wm_d3 fit on <L>_held.npz for start / both / v3 / v3 task / v3 specialised; then hr_an.py.
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
O=results/program_b/wm_gso; H=$O/icwm_headroom; L=$H/hr.log; S0=$H/start_ctx0_v3fmt.pt
log() { echo "[$(date '+%F %T')] $*" >> $L; }
LAYS="t3 h28 k03 h17 h05 h35 k09 k05 k16"
stream() {   # $1 = "" (task + near misses) or task
  for LY in $LAYS; do
    out=$H/hr_${LY}_${1:-full}.pt; [ -f $out ] && continue
    log "adapt $LY ${1:-full}"
    SITE_LAYOUT=$LY python3 -u eval/wm_adapt.py adapt $LY $S0 $out 180 20000 $1 >> $H/adapt_${1:-full}.log 2>&1 || log FAILED adapt_${LY}_${1:-full}
  done
}
log "start"
stream "" & P1=$!; stream task & P2=$!; wait $P1 $P2
log "adapt done, fits"
for LY in $LAYS; do
  for M in $S0 $O/wm_v3.pt $O/site/wm_site_${LY}.pt $O/site/wm_site_${LY}_task.pt $H/hr_${LY}_full.pt $H/hr_${LY}_task.pt; do
    echo "FIT $LY $(basename $M) $(python3 eval/wm_d3.py fit $M $O/site/${LY}_held.npz 2>/dev/null | grep '_held' | tail -1)" >> $H/fits.txt || log FAILED fit_${LY}_$(basename $M)
  done
done
python3 $SC/fitdiag/hr_an.py $H/fits.txt $H/headroom.json >> $L 2>&1 || log FAILED analysis
log HR_DONE
