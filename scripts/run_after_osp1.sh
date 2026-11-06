#!/usr/bin/env bash
# User 2026-11-05 19:45: OSP1 first, everything else queued after it. Waits for the OSP1 chain (PID given) to exit, then
# resumes, as before: the value-training chain (scripts/run_train_k5.sh; seed 2 finishes beside OSP1, so only its grading,
# then the 0.8 s margin and value) and the LCBFJ1 pool chain (scripts/run_lcbfj1.sh; finished arms are skipped, the
# interrupted Jenga arm resumes by episode; 999999 = no stage-5 chain left to stop). One pool at a time.
# usage (repo root): nohup bash scripts/run_after_osp1.sh <osp1 chain pid> > results/jenga/after_osp1_chain.log 2>&1 &
cd "$(dirname "$0")/.."
echo "waiting for $1 $(date)"
while kill -0 "$1" 2>/dev/null; do sleep 120; done
while pgrep -f "[l]sf.py sac" > /dev/null; do sleep 60; done          # the orphaned seed-2 training, if still running
echo "resume $(date)"
nohup bash scripts/run_train_k5.sh >> results/jenga/train_k5_chain.log 2>&1 &
nohup bash scripts/run_lcbfj1.sh 999999 >> results/jenga/lcbfj1_chain.log 2>&1 &
echo "relaunched $(date)"
