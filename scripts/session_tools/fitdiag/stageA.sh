#!/bin/bash
# ICWM v2 Stage A (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v2 stage A). Waits for the v1 test chain's GPU stage (OFFLINE_DONE),
# then on the GPU: 4 arms x BUDGET s, fixed held-out evaluation, site offline check (9 layouts; context 10 episodes K 64 and 180 episodes K 640).
# Equal steps per arm (ICWM2_STEPS), two arms at a time beside the v1 training (user 2026-12-02: 2-3 GPU jobs OK).
# Real: stageA.sh    Smoke: SMOKE=1 stageA.sh (CPU, 12 scenes, 15 s per arm, 1 layout)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad; SD=results/program_b/wm_gso/site
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu ICWM_MAXSC=12 OMP_NUM_THREADS=4 ICWM2_STEPS=6; O=$SC/stageA_smoke; BUDGET=15; LAYS="k03"
else
  O=results/program_b/wm_gso/icwm2; BUDGET=3300; LAYS="t3 h28 k03 h17 h05 h35 k09 k05 k16"
  export ICWM2_STEPS=40000                 # user 2026-12-02 19:55: 2-3 small GPU jobs at once OK -> start now beside v1 training; equal steps, not wall clock
fi
mkdir -p $O; L=$O/stageA.log; log() { echo "[$(date '+%F %T')] $*" >> $L; }
log start
tr() { log "train $3"; python3 -u eval/wm_icwm2.py train $1 $2 $O/$3.pt $BUDGET > $O/train_$3.log 2>&1 || log FAILED train_$3; log "trained $3 $(grep '^saved' $O/train_$3.log | cut -d' ' -f3-)"; }
# two arms at a time (with v1 training: 3 GPU jobs)
tr none 0 none_vis & tr none 1 none_hid & wait
tr summary 1 summary_hid & tr retrieval 1 retrieval_hid & wait
log "evala"; python3 -u eval/wm_icwm2.py evala $O/evala.json $O/none_vis.pt $O/none_hid.pt $O/summary_hid.pt $O/retrieval_hid.pt >> $L 2>&1 || log FAILED evala
for LY in $LAYS; do
  for A in none_vis none_hid summary_hid retrieval_hid; do
    arch=${A%_*}; hid=1; [ $A = none_vis ] && hid=0
    for NK in "10 64" "180 640"; do set -- $NK; [ $arch = none ] && [ $2 = 640 ] && continue
      B=$O/site_${LY}_${A}_K$2.pt
      python3 eval/wm_icwm2.py bake $O/$A.pt $SD/${LY}_play.npz $1 $2 $B >> $L 2>&1 || log FAILED bake_${LY}_${A}_$2
      echo "SITEFIT $LY $A K$2 $(ICWM2_ARCH=$arch ICWM2_HIDDEN=$hid ICWM2_K=$2 python3 eval/wm_icwm2.py fit $B $SD/${LY}_held.npz 2>/dev/null | grep '^{')" >> $L || log FAILED fit_${LY}_${A}_$2
      rm -f $B
    done
  done
done
python3 $SC/fitdiag/stageA_an.py $O > $O/stageA_result.json 2>> $L || log FAILED analysis
log STAGEA_DONE
