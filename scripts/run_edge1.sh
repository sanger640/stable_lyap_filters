#!/bin/bash
# EDGE stage 1 (results/edge/edge_protocol.json stage1): record -> data -> train -> gate -> grade.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 EDGE_WORKERS=16
echo "start $(date)"
$PY eval/edge_wm.py record wm 64000 600 > results/edge/record_wm.log 2>&1
$PY eval/edge_wm.py data > results/edge/data.log 2>&1; tail -1 results/edge/data.log
[ -f results/program_b/edge_v1/model/model_EDGE.pt ] || $PY eval/edge_wm.py train > results/edge/train.log 2>&1
tail -2 results/edge/train.log; echo "trained $(date)"
$PY eval/edge_wm.py gate 63100 40 > results/edge/gate.log 2>&1
$PY eval/edge_wm.py grade > results/edge/grade.log 2>&1
grep -v "^\s" results/edge/grade.log | tail -30
echo "done $(date)"
