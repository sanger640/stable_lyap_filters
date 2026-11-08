#!/bin/bash
# EDGE stage 1b (results/edge/edge_protocol.json stage1b): fresh gate scored at H8; grade output -> results/edge/grade.log
# (scripts/run_edge2.sh waits for W_PASS there).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 EDGE_WORKERS=16
echo "start $(date)"
$PY eval/edge_wm.py gate1b > results/edge/gate1b.log 2>&1
grep -v "^\s" results/edge/gate1b.log | grep -A40 '"protocol"' > results/edge/grade.log
grep "^W_PASS" results/edge/gate1b.log >> results/edge/grade.log
cat results/edge/grade.log; echo "done $(date)"
