#!/bin/bash
# EDGE stage 2 (results/edge/edge_protocol.json stage2): waits for stage 1's verdict; runs only if W_PASS=1.
# values (fx = irreversible fragility, irr = plain irreversibility, uni = labelled UNISafe on fall labels) -> gamma calibration -> 600 paired
# test episodes per arm -> analysis. One GPU pool at a time; CPU pools (fall labels, policy arm) alongside are single-GPU-free.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 IRRM_NSI=1
L=results/edge/s2; mkdir -p $L
until grep -q "^W_PASS=" results/edge/grade.log 2>/dev/null; do sleep 120; done
grep -q "^W_PASS=1" results/edge/grade.log || { echo "stage 1 failed, stage 2 not run $(date)"; exit 0; }
echo "stage 2 start $(date)"
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
step record_cal $PY eval/edge_wm.py record cal 65000 100
step test_policy env EDGE_ARM=policy $PY eval/edge_filter.py run test_policy 66000 600 24
step resets $PY eval/edge_value.py resets
step lfmargin $PY eval/edge_value.py lfmargin
step thr $PY eval/edge_value.py thr
step labels $PY eval/edge_value.py labels
step held $PY eval/edge_value.py held
step margin env IRRM_NSI_MODE=flat $PY eval/edge_value.py margin
step irr_margin $PY eval/edge_value.py irr_margin
step fall $PY eval/edge_value.py fall
step unisafe_data $PY eval/edge_value.py unisafe_data
step ens $PY eval/edge_value.py ens
step value_fx $PY eval/edge_value.py value
step value_irr $PY eval/edge_value.py value_irr
step value_uni $PY eval/edge_value.py unisafe
for v in value_ensif16.pt value_eirr16.pt value_eunisafe.pt; do step vgate_$v $PY eval/edge_value.py vgate $v; done
step calib_fx $PY eval/edge_filter.py calib fx value_ensif16.pt
step calib_irr $PY eval/edge_filter.py calib irr value_eirr16.pt
GFX=$(grep -oP '^GAMMA=\K.*' $L/calib_fx.log); GIRR=$(grep -oP '^GAMMA=\K.*' $L/calib_irr.log); echo "gamma fx $GFX irr $GIRR"
step test_fx env EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$GFX $PY eval/edge_filter.py run test_fx 66000 600 6
step test_irr env EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$GIRR $PY eval/edge_filter.py run test_irr 66000 600 6
step test_uni env EDGE_ARM=uni $PY eval/edge_filter.py run test_uni 66000 600 6
ANALYSIS_TASK=edge $PY eval/pour_analysis.py > results/edge/stage2_analysis.log 2>&1; grep -E "^P[0-9]=" results/edge/stage2_analysis.log
echo "done $(date)"
