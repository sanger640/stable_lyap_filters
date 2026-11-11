#!/bin/bash
# AMT1 (results/edge/edge_protocol.json amt1): edge filters with the policy action's own undo margin in the check (level test).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
L=results/edge/amt1; mkdir -p $L
G() { $PY -c "import json;print(json.load(open('results/edge/calib_$1.json'))['gamma'])"; }
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
arms() {   # $1 tag (2x|1x)  $2 seed0  $3 n ; noise env is exported by the caller
  step $1_policy env EDGE_ARM=policy $PY eval/edge_filter.py run amt_$1_policy $2 $3 16
  step $1_irr env EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$(G irr) $PY eval/edge_filter.py run amt_$1_irr $2 $3 6
  step $1_irr_am env EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$(G irr) LSF_IRR_CHECK=margin_irr_nl16.pt LSF_IRR_CHECK_MODE=level $PY eval/edge_filter.py run amt_$1_irr_am $2 $3 6
  step $1_fx env EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$(G fx) $PY eval/edge_filter.py run amt_$1_fx $2 $3 6
  step $1_fx_am env EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$(G fx) LSF_IRR_CHECK=margin_nsif_nl16.pt LSF_IRR_CHECK_MODE=level $PY eval/edge_filter.py run amt_$1_fx_am $2 $3 6
}
echo "start $(date)"
arms 2x 79000 600
export EDGE_NOISE=1 LSF_ALEA_SCALE=1
arms 1x 77000 1200
$PY eval/amt1_analysis.py > results/edge/amt1_analysis.log 2>&1; grep -E "^A[0-9]=" results/edge/amt1_analysis.log
echo "done $(date)"
