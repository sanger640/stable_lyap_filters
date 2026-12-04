#!/bin/bash
# Reptile meta-training (pnp_protocol state_filter_v2.wm_gso.wm_learner, method (a)); go rule passed 2026-12-02 (site specialisation:
# median R over 9 layouts 0.14 -> 0.43). Waits until the task chain's GPU part is over (its first CPU arm starts), then: speed probe
# (60 outer steps), steps = v3's training time (16,796 s) / probe s-per-step, meta-train with 4 checkpoints.
# Real: meta_chain.sh     Smoke: SMOKE=1 meta_chain.sh (CPU, tiny data, no wait)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1
O=results/program_b/wm_gso; LD=$O/learner; SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
DATA=$O/bundles500k.npz,$LD/bundles_short100k.npz,$LD/bundles_short2_100k.npz
if [ "${SMOKE:-0}" = 1 ]; then
  export WM_DEV=cpu WM_META_MAX=3000; L=$SC/meta_smoke.log; OUTD=$SC/meta_smoke; NP=3; BUDGET=4
else
  L=$LD/meta.log; OUTD=$LD; NP=60; BUDGET=16796
  while ! grep -q "start site_.*_task\|TASK_DONE" $O/task.log 2>/dev/null; do sleep 60; done
fi
mkdir -p $OUTD
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "probe $NP outer steps"
python3 -u eval/wm_meta.py meta $OUTD/meta_probe.pt $NP $DATA >> $L 2>&1 || { log FAILED probe; exit 1; }
W=$(grep "^outer $((NP-1)) " $L | tail -1 | awk '{print $NF}')
[ -n "$W" ] && [ "$W" -gt 0 ] 2>/dev/null || W=1
STEPS=$(( BUDGET * NP / W )); [ "$STEPS" -lt 4 ] && STEPS=4; EVERY=$(( STEPS / 4 ))
log "probe wall_s $W for $NP outer steps -> $STEPS outer steps (budget $BUDGET s), checkpoint every $EVERY"
rm -f $OUTD/meta_probe.pt
python3 -u eval/wm_meta.py meta $OUTD/wm_meta.pt $STEPS $DATA $EVERY >> $L 2>&1 || { log FAILED meta; exit 1; }
log META_DONE
