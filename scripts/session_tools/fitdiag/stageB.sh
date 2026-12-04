#!/bin/bash
# ICWM v2 Stage B (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v2 'stage B draft v2 (after stage A)', approved 2026-12-02 23:4x with
# context dropout, recording after the v1 test). Waits for the v1 test chain (ICWM_TEST_DONE, or its process gone), then:
# 1 record 1,000 scenes x 20 episodes with per-object random physics (10 CPU workers)   2 train 4 arms, 2 at a time, ICWM2_STEPS each
# 3 evalb (held-out random physics: loss, recall, shuffled / empty / bundle context, probe)   4 site check (9 nominal layouts)   5 bars
# Real: stageB.sh <v1 test chain PID>    Smoke: SMOKE=1 stageB.sh (6 scenes x 12 episodes, CPU, 6 steps, 1 layout)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad; SD=results/program_b/wm_gso/site
if [ "${SMOKE:-0}" = 1 ]; then
  O=$SC/icwm2b_smoke; export ICWM2B_OUT=$O ICWM2B_SC=$O/scenes ICWM2B_ONLY=g000,g001,g002,m000,m001,m002 WM_DEV=cpu OMP_NUM_THREADS=4 ICWM2_STEPS=6
  NEP=12; PR=6; LAYS="k03"
else
  O=results/program_b/wm_gso/icwm2b; export ICWM2B_OUT=$O ICWM2B_SC=$O/scenes ICWM2_STEPS=40000; NEP=20; PR=10; LAYS="t3 h28 k03 h17 h05 h35 k09 k05 k16"
  TL=results/program_b/wm_gso/icwm/test/test.log
  while ! grep -q ICWM_TEST_DONE $TL 2>/dev/null && kill -0 $1 2>/dev/null; do sleep 120; done
fi
mkdir -p $O; L=$O/stageB.log; log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "start (v1 test: $(grep -c ICWM_TEST_DONE results/program_b/wm_gso/icwm/test/test.log 2>/dev/null) done marker)"
python3 -u eval/icwm_scenes_phys.py record $NEP $PR > $O/record.log 2>&1 || log FAILED record
grep -q RECORD_DONE $O/record.log && log "recorded $(grep RECORD_DONE $O/record.log)" || { log FAILED record; exit 1; }
tr() { log "train $1_$2"; python3 -u eval/wm_icwm2b.py train $1 $2 $O/$1_$2.pt > $O/train_$1_$2.log 2>&1 || log FAILED train_$1_$2; log "trained $1_$2 $(grep '^saved' $O/train_$1_$2.log | cut -d' ' -f3-)"; }
tr none true & tr none nom & wait
tr retrieval nom & tr summary nom & wait
log evalb; python3 -u eval/wm_icwm2b.py evalb $O/evalb.json $O/none_true.pt $O/none_nom.pt $O/retrieval_nom.pt $O/summary_nom.pt >> $L 2>&1 || log FAILED evalb
for LY in $LAYS; do
  for A in none_true none_nom retrieval_nom summary_nom; do arch=${A%_*}
    B=$O/site_${LY}_${A}.pt
    python3 eval/wm_icwm2.py bake $O/$A.pt $SD/${LY}_play.npz 10 64 $B >> $L 2>&1 || log FAILED bake_${LY}_${A}
    echo "SITEFIT $LY $A $(ICWM2_ARCH=$arch ICWM2_HIDDEN=0 ICWM2_K=64 python3 eval/wm_icwm2.py fit $B $SD/${LY}_held.npz 2>/dev/null | grep '^{')" >> $L || log FAILED fit_${LY}_${A}
    rm -f $B
  done
done
python3 $SC/fitdiag/stageB_an.py $O > $O/stageB_result.json 2>> $L || log FAILED analysis
log STAGEB_DONE
