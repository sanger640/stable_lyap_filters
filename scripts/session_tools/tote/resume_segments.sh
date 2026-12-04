#!/bin/bash
# Fallback (user 2026-11-27): resume the tote C10g arm in segments with fresh workers, so worker memory never builds up.
# Each segment runs at most SEG seconds in its own process group, then the whole group is killed; the runner skips finished episodes.
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl PNP_VARY=1 PNP_ARM=chunk
L=results/pnp/tote_full.log; F=results/pnp/vary/state/rollouts/tote_c10g_fresh.jsonl; SEG=${SEG:-2400}
fix_tail() { python3 - "$F" <<'PY'
import json, sys
p = sys.argv[1]; lines = open(p).read().splitlines(); good = []
for l in lines:
    try:
        json.loads(l); good.append(l)
    except Exception:
        print("dropped a partial line", flush=True)
open(p, "w").write("".join(x + "\n" for x in good))
PY
}
while [ "$(wc -l < $F)" -lt 891 ]; do
  echo "[$(date '+%F %T')] segment start, done $(wc -l < $F)" >> $L
  setsid python -u eval/pnp_tote.py run tote_c10g_fresh 190000 33 6 >> $L 2>&1 &
  PID=$!; END=$(( $(date +%s) + SEG ))
  while kill -0 $PID 2>/dev/null && [ $(date +%s) -lt $END ]; do sleep 20; done
  if kill -0 $PID 2>/dev/null; then kill -TERM -- -$PID 2>/dev/null; sleep 10; kill -KILL -- -$PID 2>/dev/null; echo "[$(date '+%F %T')] segment stopped for fresh workers" >> $L; fi
  wait $PID 2>/dev/null; sleep 5; fix_tail >> $L
done
echo "FULL DONE" >> $L
