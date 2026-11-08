#!/bin/bash
# POUR stage 1 (results/pour/pour_protocol.json stage1): record -> PCA -> futures -> model_POUR -> gate (W1, W2).
# One GPU worker pool at a time (data uses 6 DINOv2 workers; nothing else on the GPU).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 POUR_WORKERS=16
echo "start $(date)"
$PY eval/pour_wm.py record wm 52000 150 > results/pour/record_wm.log 2>&1
$PY eval/pour_wm.py record pca 52150 50 > results/pour/record_pca.log 2>&1; echo "recorded $(date)"
[ -f results/program_b/pour_v1/pca_pour.pt ] || $PY eval/pour_wm.py pca > results/pour/pca.log 2>&1
grep "pca tokens" results/pour/pca.log; echo "pca $(date)"
$PY eval/pour_wm.py data > results/pour/data.log 2>&1; tail -1 results/pour/data.log; echo "data $(date)"
$PY eval/pour_wm.py train > results/pour/train.log 2>&1; grep trained results/pour/train.log; echo "trained $(date)"
$PY eval/pour_wm.py gate 53000 40 > results/pour/gate.log 2>&1; echo "gate rows $(date)"
$PY eval/pour_wm.py grade > results/pour/grade.log 2>&1; grep -E "W_PASS|auroc|clean_pour" results/pour/grade.log
echo "done $(date)"
