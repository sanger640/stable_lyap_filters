#!/bin/bash
# POUR stage2_tilt (results/pour/pour_protocol.json stage2_tilt): the irreversibility filters with the cup tilt in the undo
# test, the value's actor and the edit (LSF_D4=1). Single-process steps now; values and test pools after the edge chains.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
V1=$(pwd)/results/program_b/pour_v1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 IRRM_NSI=1 LSF_D4=1 POUR_LSF=$V1/lsf_tilt POUR_RESULTS=$(pwd)/results/pour/tilt LSF_OUT=$V1/lsf_tilt
L=results/pour/tilt/s2; mkdir -p $L $POUR_LSF
for f in train_reset_z.npy train_reset_prop.npy train_reset_plan.npy train_reset_moving.npy train_reset_keys.json lf_spread.npy margin_lf.pt; do
  [ -e $POUR_LSF/$f ] || cp $V1/lsf/$f $POUR_LSF/$f; done          # state-only inputs, unchanged by the tilt dimension
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
echo "start $(date)"
step thr $PY eval/pour_value.py thr
step labels $PY eval/pour_value.py labels
step held $PY eval/pour_value.py held
step margin env IRRM_NSI_MODE=flat $PY eval/pour_value.py margin
step irr_margin $PY eval/pour_value.py irr_margin
while pgrep -f "[r]un_kone1s2.sh|[r]un_estop1.sh" >/dev/null; do sleep 120; done
step value_fx $PY eval/pour_value.py value
step value_irr $PY eval/pour_value.py value_irr
for v in value_pnsif16.pt value_pirr16.pt; do step vgate_$v $PY eval/pour_value.py vgate $v; done
step calib_fx $PY eval/pour_filter.py calib tfx value_pnsif16.pt
step calib_irr $PY eval/pour_filter.py calib tirr value_pirr16.pt
GFX=$(grep -oP '^GAMMA=\K.*' $L/calib_fx.log); GIRR=$(grep -oP '^GAMMA=\K.*' $L/calib_irr.log); echo "gamma fx $GFX irr $GIRR"
step test_fx env POUR_ARM=lfc LSF_VALUE_NAME=value_pnsif16.pt LSF_CBF_GAMMA=$GFX $PY eval/pour_filter.py run test_tfx 55000 600 6
step test_irr env POUR_ARM=lfc LSF_VALUE_NAME=value_pirr16.pt LSF_CBF_GAMMA=$GIRR $PY eval/pour_filter.py run test_tirr 55000 600 6
$PY eval/pour_tilt_analysis.py > results/pour/stage2_tilt_analysis.log 2>&1; grep -E "^T[0-9]=" results/pour/stage2_tilt_analysis.log
echo "done $(date)"
