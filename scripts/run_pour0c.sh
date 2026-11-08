#!/bin/bash
# POUR stage 0b variant C (results/pour/pour_protocol.json stage0b_C): tipping glass; waits for the B chain to exit.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 POUR_WORKERS=16 POUR_VIEW=side
while ps -p 1338988 >/dev/null 2>&1; do sleep 20; done
echo "start $(date)"
# C: light tipping glass, side camera
export POUR_VARIANT=glass
mkdir -p results/pour/glass
[ -f results/pour/glass/select.json ] || $PY eval/pour_task.py select > results/pour/glass/select.log 2>&1
tail -1 results/pour/glass/select.log
[ -f results/pour/glass/fork.json ] || $PY eval/pour_task.py fork 32 51000 > results/pour/glass/fork.log 2>&1
[ -f results/pour/glass/fork_control.json ] || $PY eval/pour_task.py fork 8 51100 control > results/pour/glass/fork_control.log 2>&1
$PY eval/pour_wm.py record pca 52150 30 > results/pour/glass/record_pca.log 2>&1
$PY eval/pour_wm.py record ceil 53000 40 > results/pour/glass/record_ceil.log 2>&1
[ -f results/program_b/pour_glass_side/pca_pour.pt ] || $PY eval/pour_wm.py pca > results/pour/glass/pca.log 2>&1
[ -f results/pour/glass/ceiling_side.json ] || $PY eval/pour_diag.py ceiling0b ceil > results/pour/glass/ceiling_side.log 2>&1
grep -v "^\s" results/pour/glass/ceiling_side.log | tail -25
$PY - <<'PY'
import json
f=json.load(open('results/pour/glass/fork.json')); c=json.load(open('results/pour/glass/fork_control.json')); g=json.load(open('results/pour/glass/ceiling_side.json'))
b=dict(f['bars']); b['B5_control_zero_forks']=c['forks']==0; b['C1']=g['C1_auroc_ge_0.80']; b['C2']=g['C2_clean_flag_le_0.20']
print('bars',b); print('STAGE0B_PICK=C_glass_side' if all(b.values()) else 'STAGE0B_PICK=none')
PY
echo "done $(date)"
