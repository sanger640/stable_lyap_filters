#!/usr/bin/env bash
# OSP1 (results/osp1/protocol.json): waits for the value-training chain (PID given) to exit (the GPU is full), then trains
# P_fast and PUS_fast (plain starts) and grades them on panels 7 and 6. Single process.
# usage (repo root): nohup bash scripts/run_osp1.sh <train_k5 chain pid> > results/osp1/chain.log 2>&1 &
cd "$(dirname "$0")/.."
echo "waiting for $1 $(date)"
while kill -0 "$1" 2>/dev/null; do sleep 300; done
echo "start $(date)"
FAST_TRAIN_Z_ON_CPU=1 PYTHONUNBUFFERED=1 /home/corey/wksp/dp_venv/bin/python eval/osp1.py > results/osp1/run.log 2>&1
echo "OSP1 done $(date)"; tail -12 results/osp1/run.log
