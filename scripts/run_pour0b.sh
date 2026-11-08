#!/bin/bash
# POUR stage 0b (results/pour/pour_protocol.json stage0b): representation ceiling per variant, in order; stops at the first pass.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 POUR_WORKERS=16 POUR_VIEW=side
echo "start $(date)"
# A: stage-0 scene, side camera
export POUR_VARIANT=
[ -f results/program_b/pour_base_side/pca_pour.pt ] || $PY -c "import sys;sys.path[:0]=['eval','src'];import pour_wm as W;W.pca()" > results/pour/pca_base_side.log 2>&1
[ -f results/pour/ceiling_side.json ] || $PY eval/pour_diag.py ceiling0b gate > results/pour/ceiling_side.log 2>&1
grep -v "^\s" results/pour/ceiling_side.log | tail -25; echo "A done $(date)"
if grep -q "^CEIL_PASS=1" results/pour/ceiling_side.log; then echo "STAGE0B_PICK=A_base_side"; exit 0; fi
# B: 8 big balls, side camera
export POUR_VARIANT=big
mkdir -p results/pour/big
[ -f results/pour/big/select.json ] || $PY eval/pour_task.py select > results/pour/big/select.log 2>&1
tail -1 results/pour/big/select.log
[ -f results/pour/big/fork.json ] || $PY eval/pour_task.py fork 32 51000 > results/pour/big/fork.log 2>&1
[ -f results/pour/big/fork_control.json ] || $PY eval/pour_task.py fork 8 51100 control > results/pour/big/fork_control.log 2>&1
$PY eval/pour_wm.py record pca 52150 30 > results/pour/big/record_pca.log 2>&1
$PY eval/pour_wm.py record ceil 53000 40 > results/pour/big/record_ceil.log 2>&1
[ -f results/program_b/pour_big_side/pca_pour.pt ] || $PY eval/pour_wm.py pca > results/pour/big/pca.log 2>&1
[ -f results/pour/big/ceiling_side.json ] || $PY eval/pour_diag.py ceiling0b ceil > results/pour/big/ceiling_side.log 2>&1
grep -v "^\s" results/pour/big/ceiling_side.log | tail -25
$PY - <<'PY'
import json
f=json.load(open('results/pour/big/fork.json')); c=json.load(open('results/pour/big/fork_control.json')); g=json.load(open('results/pour/big/ceiling_side.json'))
b=dict(f['bars']); b['B5_control_zero_forks']=c['forks']==0; b['C1']=g['C1_auroc_ge_0.80']; b['C2']=g['C2_clean_flag_le_0.20']
print('bars',b); print('STAGE0B_PICK=B_big_side' if all(b.values()) else 'STAGE0B_PICK=none')
PY
echo "done $(date)"
