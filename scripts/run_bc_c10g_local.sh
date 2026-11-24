#!/bin/bash
# BC + headline critic _C10g on A-E and clutter, run locally while Nibi is down (planned outage 2026-11-24 08:00 to 11-25 16:00 EST).
# Same code path, device and seeds as the local BC references (bc_{fresh,clut}_policy, bc_{fresh,clut}_C100g; scripts/run_c100g_followups.sh).
# Stall watchdog: kill the pool if the rollouts file stops growing for 20 min (pnp runs resume by episode).
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/bc_c10g_local.log; PY=/home/corey/wksp/dp_venv/bin/python
source scripts/best_filter_env.sh; export MUJOCO_GL=egl PNP_NOBJ=8 PNP_ARM=chunk PNP_BC=results/pnp/bc/bc_v1.pt JF_SUFFIX=_C10g
run() {  # tag layouts
  F=$R/rollouts/$1.jsonl
  PNP_LAYOUTS=$2 $PY eval/pnp_bc.py run $1 140000 200 16 >> $L 2>&1 &
  P=$!; last=0; idle=0
  while kill -0 $P 2>/dev/null; do
    sleep 60; n=$(wc -l < $F 2>/dev/null || echo 0)
    if [ "$n" -gt "$last" ]; then last=$n; idle=0; else idle=$((idle + 1)); fi
    if [ $idle -ge 20 ]; then echo "STALL $1 at $n episodes $(date)" >> $L; pkill -P $P; kill $P; fi
  done
  echo "$1 finished with $(wc -l < $F) episodes $(date)" >> $L
}
run bc_fresh_C10g ABCDE
run bc_clut_C10g t0,t1,t2,t3,t4
