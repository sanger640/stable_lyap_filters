#!/bin/bash
# ESTOP1 (results/edge/edge_protocol.json estop1): latched stop on the edge task. Dev sweep (seeds 65000-65099) -> tau per value
# -> fresh test (seeds 72000-72599). Pools of 4 workers alongside the KONE1 stage 2 value training (a single process).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
L=results/edge/estop1; mkdir -p $L
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
echo "start $(date)"
step dev_policy env EDGE_ARM=policy $PY eval/edge_filter.py run estop_dev_policy 65000 100 16
for t in 0.1 0.2 0.3 0.4 0.5; do
  step dev_fx_$t env EDGE_ARM=stop LSF_VALUE_NAME=value_ensif16.pt EDGE_STOP_TAU=$t $PY eval/edge_filter.py run estop_dev_fx_$t 65000 100 4
  step dev_irr_$t env EDGE_ARM=stop LSF_VALUE_NAME=value_eirr16.pt EDGE_STOP_TAU=$t $PY eval/edge_filter.py run estop_dev_irr_$t 65000 100 4
done
$PY eval/estop_analysis.py select > $L/select.log 2>&1
TFX=$(grep -oP '^TAU_FX=\K.*' $L/select.log); TIRR=$(grep -oP '^TAU_IRR=\K.*' $L/select.log); echo "tau fx $TFX irr $TIRR"
[ -n "$TFX" ] && [ -n "$TIRR" ] || { echo "selection FAILED"; exit 1; }
step test_policy env EDGE_ARM=policy $PY eval/edge_filter.py run estop_test_policy 72000 600 16
step test_fx env EDGE_ARM=stop LSF_VALUE_NAME=value_ensif16.pt EDGE_STOP_TAU=$TFX $PY eval/edge_filter.py run estop_test_fx 72000 600 4
step test_irr env EDGE_ARM=stop LSF_VALUE_NAME=value_eirr16.pt EDGE_STOP_TAU=$TIRR $PY eval/edge_filter.py run estop_test_irr 72000 600 4
$PY eval/estop_analysis.py test > results/edge/estop1_analysis.log 2>&1; grep -E "^S[0-9]=" results/edge/estop1_analysis.log
echo "done $(date)"
