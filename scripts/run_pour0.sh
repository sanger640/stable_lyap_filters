#!/bin/bash
# POUR stage 0 (results/pour/pour_protocol.json): size rule -> fork check (64) -> zero-noise control (8). CPU pools only.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
echo "start $(date)"
[ -f results/pour/select.json ] || $PY eval/pour_task.py select > results/pour/select.log 2>&1
tail -1 results/pour/select.log; echo "selected $(date)"
[ -f results/pour/fork.json ] || $PY eval/pour_task.py fork 64 51000 > results/pour/fork.log 2>&1
echo "fork done $(date)"
[ -f results/pour/fork_control.json ] || $PY eval/pour_task.py fork 8 51100 control > results/pour/fork_control.log 2>&1
echo "control done $(date)"
$PY - <<'PY'
import json
f=json.load(open('results/pour/fork.json')); c=json.load(open('results/pour/fork_control.json'))
b=dict(f['bars']); b['B5_control_zero_forks']=c['forks']==0
print('bars',b); print('STAGE0', 'PASS' if all(b.values()) else 'FAIL')
PY
echo "done $(date)"
