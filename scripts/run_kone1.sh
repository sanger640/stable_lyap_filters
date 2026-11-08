#!/bin/bash
# KONE1 (results/edge/edge_protocol.json kone1): 1-future-per-start edge world model vs model_EDGE.
# recording now; data / train / gate wait for the EDGE stage 2 chain (one GPU pool at a time).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 EDGE_WORKERS=16 EDGE_WM_V1=results/program_b/edge_k1 EDGE_K=1 EDGE_N_TRAIN=24000 EDGE_N_VAL=300 EDGE_VAL_FROM=71040
export EDGE_WM_V1=$(pwd)/$EDGE_WM_V1
L=results/edge/kone1; mkdir -p $L
echo "start $(date)"
$PY eval/edge_wm.py record wm 67000 4100 > $L/record.log 2>&1; tail -1 $L/record.log
while pgrep -f "[r]un_edge2.sh" >/dev/null; do sleep 120; done
echo "stage 2 chain gone $(date)"
$PY eval/edge_wm.py data > $L/data.log 2>&1; tail -1 $L/data.log
[ -f $EDGE_WM_V1/model/model_EDGE_K1.pt ] || $PY eval/edge_wm.py train EDGE_K1 > $L/train.log 2>&1; tail -1 $L/train.log
$PY eval/edge_wm.py kone1 EDGE_K1 > $L/gate.log 2>&1
grep -v "^\s" $L/gate.log | grep "W_PASS\|auroc" ; echo "done $(date)"
