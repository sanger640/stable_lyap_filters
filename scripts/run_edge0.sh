#!/bin/bash
# EDGE stage 0 (results/edge/edge_protocol.json stage0): margin rule -> fork check -> control -> recordings -> PCA -> ceiling.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 EDGE_WORKERS=16
echo "start $(date)"
[ -f results/edge/select.json ] || $PY eval/edge_task.py select > results/edge/select.log 2>&1
[ -f results/edge/select.json ] || { echo "select failed"; exit 1; }
tail -1 results/edge/select.log
[ -f results/edge/fork.json ] || $PY eval/edge_task.py fork 32 61000 > results/edge/fork.log 2>&1
[ -f results/edge/fork_control.json ] || $PY eval/edge_task.py fork 8 61100 control > results/edge/fork_control.log 2>&1
$PY eval/edge_wm.py record pca 62150 30 > results/edge/record_pca.log 2>&1
$PY eval/edge_wm.py record ceil 63000 40 > results/edge/record_ceil.log 2>&1
[ -f results/program_b/edge_v1/pca_edge.pt ] || $PY eval/edge_wm.py pca > results/edge/pca.log 2>&1
[ -f results/edge/ceiling.json ] || $PY eval/edge_wm.py ceiling ceil > results/edge/ceiling.log 2>&1
grep -v "^\s" results/edge/ceiling.log | tail -25
$PY - <<'PY'
import json
f=json.load(open('results/edge/fork.json')); c=json.load(open('results/edge/fork_control.json')); g=json.load(open('results/edge/ceiling.json'))
print({k:f[k] for k in ('margin_mm','episode_success','episode_fell','points','forks','fork_share','fork_share_of_any','all_bad','forks_by_phase')})
b=dict(f['bars']); b['B5_control_zero_forks']=c['forks']==0; b['C1']=g['C1_auroc_ge_0.80']; b['C2']=g['C2_clean_flag_le_0.20']
print('bars',b); print('EDGE_STAGE0', 'PASS' if all(b.values()) else 'FAIL')
PY
echo "done $(date)"
