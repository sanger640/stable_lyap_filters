#!/bin/bash
# NX1 (results/edge/edge_protocol.json nx1, results/pour/pour_protocol.json nx1): stage 2's filters at 1x execution noise on
# fresh episodes (edge 74000-74599, pour 56000-56599). Stage 2's values and gammas; imagined execution noise matched (1x).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 EDGE_NOISE=1 POUR_NOISE=1 LSF_ALEA_SCALE=1
L=results/edge/nx1; mkdir -p $L
G() { $PY -c "import json;print(json.load(open('results/$1/calib_$2.json'))['gamma'])"; }
step() { local name=$1; shift; [ -f $L/$name.done ] && return; while pgrep -f "[p]our_filter.py run test_t" >/dev/null; do sleep 60; done
  echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
echo "start $(date)"
step edge_policy env EDGE_ARM=policy $PY eval/edge_filter.py run test_policy_1x 74000 600 16
step edge_fx env EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$(G edge fx) $PY eval/edge_filter.py run test_fx_1x 74000 600 4
step edge_irr env EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$(G edge irr) $PY eval/edge_filter.py run test_irr_1x 74000 600 4
step edge_uni env EDGE_ARM=uni $PY eval/edge_filter.py run test_uni_1x 74000 600 4
ANALYSIS_TASK=edge $PY eval/pour_analysis.py _1x > results/edge/nx1_analysis.log 2>&1; echo "edge $(grep -E '^P[0-9]=' results/edge/nx1_analysis.log | tr '\n' ' ')"
step pour_policy env POUR_ARM=policy $PY eval/pour_filter.py run test_policy_1x 56000 600 16
step pour_fx env POUR_ARM=lfc LSF_VALUE_NAME=value_pnsif16.pt LSF_CBF_GAMMA=$(G pour fx) $PY eval/pour_filter.py run test_fx_1x 56000 600 4
step pour_irr env POUR_ARM=lfc LSF_VALUE_NAME=value_pirr16.pt LSF_CBF_GAMMA=$(G pour irr) $PY eval/pour_filter.py run test_irr_1x 56000 600 4
ANALYSIS_TASK=pour $PY eval/pour_analysis.py _1x > results/pour/nx1_analysis.log 2>&1; echo "pour $(grep -E '^P[0-9]=' results/pour/nx1_analysis.log | tr '\n' ' ')"
echo "done $(date)"
