#!/usr/bin/env bash
# Policy alone on LCBFJ1's 600 Jenga episodes (user 2026-11-24 "sure queue it"; fills the gap in FINDINGS LCBFJ1: no policy-alone arm).
# Same settings as the LCBFJ1 / ACAL1 arms (scripts/run_lcbfj1.sh jenga()): episodes 27400-27999, policy seed 4000 + i, settled start,
# 120 chunks, HARD_OFF, per-episode seeds, 6 shards; no hook at all (mode "record": the diffusion policy alone). 2x noise first, then 1x.
# Waits for the local C10g replication chain (PID given) to exit: one pool / GPU job at a time.
# usage (repo root): nohup bash scripts/run_jenga_policy_alone.sh <chain pid> > results/jenga/policy_alone_chain.log 2>&1 &
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "start $(date)"
for nz in 2 1; do
  tag=_pa_${nz}x
  if [ "$(ls results/program_b/policy_rollouts/paired_record$tag/ep*.json 2>/dev/null | wc -l)" -lt 600 ]; then
    echo "$tag start $(date)"
    for i in 0 1 2 3 4 5; do
      env -u LSF_OUT MUJOCO_GL=egl PER_EPISODE_SEEDS=1 PAIRED_PER_EP=1 PAIRED_TAG=$tag EP_OFFSET=27400 SHARD=$i/6 EXEC_NOISE_SCALE=$nz HARD_OFF=1 \
        PAIRED_MAX_CHUNKS=120 PYTHONUNBUFFERED=1 $PY eval/policy_rollout.py paired record 600 >> logs/jpa${tag}_$i.out 2>&1 &
    done
    wait
  fi
  echo "$tag done $(ls results/program_b/policy_rollouts/paired_record$tag/ep*.json | wc -l) episodes $(date)"
done
echo "end $(date)"
