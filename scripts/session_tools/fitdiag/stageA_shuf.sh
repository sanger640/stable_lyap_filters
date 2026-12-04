#!/bin/bash
# Stage A shuffled-context control (evaluation only; user 2026-12-02). Waits for STAGEA_DONE (never touches the running Stage A chain), then:
# 1 held-out set: each scene with another scene's context (wm_icwm2_shuf.py evals) -> evala_shuf.json
# 2 site offline: each layout's model baked with a DONOR layout's 10-episode K64 context, fit on the layout's own held-out windows
# 3 stageA_shuf_an.py -> stageA_shuf_result.json
# Real: stageA_shuf.sh    Smoke: SMOKE=1 stageA_shuf.sh (CPU, 12 scenes, smoke checkpoints, 2 layouts)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad; SD=results/program_b/wm_gso/site
# donor layout: same number of objects where possible (5: t3 h28 h05 h35 k05 k16 rotate; k03 6 <-> k09 7; h17 2 <- h05)
declare -A DON=([t3]=h28 [h28]=h05 [h05]=h35 [h35]=k05 [k05]=k16 [k16]=t3 [k03]=k09 [k09]=k03 [h17]=h05)
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu ICWM_MAXSC=12 OMP_NUM_THREADS=4; O=$SC/stageA_smoke; LAYS="k03 t3"
else
  O=results/program_b/wm_gso/icwm2; LAYS="t3 h28 k03 h17 h05 h35 k09 k05 k16"
  while ! grep -q STAGEA_DONE $O/stageA.log 2>/dev/null; do grep -q FAILED $O/stageA.log 2>/dev/null && { echo "stage A FAILED, control not run" >> $O/shuf.log; exit 1; }; sleep 60; done
fi
L=$O/shuf.log; log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "start shuffled-context control"
python3 -u eval/wm_icwm2_shuf.py evals $O/evala_shuf.json $O/summary_hid.pt $O/retrieval_hid.pt >> $L 2>&1 || log FAILED evals
for LY in $LAYS; do D=${DON[$LY]}
  for A in summary_hid retrieval_hid; do arch=${A%_*}
    B=$O/shuf_${LY}_${A}_K64.pt
    python3 eval/wm_icwm2.py bake $O/$A.pt $SD/${D}_play.npz 10 64 $B >> $L 2>&1 || log FAILED bake_${LY}_${A}
    echo "SHUFFIT $LY $A donor $D $(ICWM2_ARCH=$arch ICWM2_HIDDEN=1 ICWM2_K=64 python3 eval/wm_icwm2.py fit $B $SD/${LY}_held.npz 2>/dev/null | grep '^{')" >> $L || log FAILED fit_${LY}_${A}
    rm -f $B
  done
done
python3 $SC/fitdiag/stageA_shuf_an.py $O > $O/stageA_shuf_result.json 2>> $L || log FAILED analysis
log SHUF_DONE
