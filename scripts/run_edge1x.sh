#!/bin/bash
# T1X (results/edge/edge_protocol.json t1x): edge stage 2's three values retrained at 1x noise (undo labels, value imagination,
# calibration), tested at 1x on fresh episodes 75000-76199 against the expert and the 2x-trained filters.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
V1=$(pwd)/results/program_b/edge_v1; NEW=$V1/lsf_1x; OLD=$V1/lsf
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 IRRM_NSI=1 IRRM_S=1 LSF_ALEA_SCALE=1 EDGE_UNI_ALEA_SCALE=1 EDGE_NOISE=1 EDGE_CAL_TAG=cal1x \
  EDGE_LSF=$NEW LSF_OUT=$NEW EDGE_RESULTS=$(pwd)/results/edge/t1x
L=results/edge/t1x/s2; mkdir -p $L $NEW
for f in train_reset_z.npy train_reset_prop.npy train_reset_plan.npy train_reset_moving.npy train_reset_keys.json lf_spread.npy margin_lf.pt \
         train_z.npy train_prop.npy train_fail.npy val_z.npy val_prop.npy val_fail.npy classifier.pt; do [ -e $NEW/$f ] || cp $OLD/$f $NEW/$f; done   # noise-independent inputs
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
pool() { while pgrep -f "[r]un_pour_tilt.sh" >/dev/null; do sleep 120; done; step "$@"; }
G() { $PY -c "import json;print(json.load(open('results/edge/calib_$1.json'))['gamma'])"; }
echo "start $(date)"
step record_cal $PY eval/edge_wm.py record cal1x 76500 100
step thr $PY eval/edge_value.py thr
step labels $PY eval/edge_value.py labels
step held $PY eval/edge_value.py held
step margin env IRRM_NSI_MODE=flat $PY eval/edge_value.py margin
step irr_margin $PY eval/edge_value.py irr_margin
while pgrep -f "[r]un_pour_tilt.sh" >/dev/null; do sleep 120; done
step value_fx $PY eval/edge_value.py value
step value_irr $PY eval/edge_value.py value_irr
step value_uni $PY eval/edge_value.py unisafe
for v in value_ensif16.pt value_eirr16.pt value_eunisafe.pt; do step vgate_$v $PY eval/edge_value.py vgate $v; done
step calib_fx $PY eval/edge_filter.py calib fx1x value_ensif16.pt
step calib_irr $PY eval/edge_filter.py calib irr1x value_eirr16.pt
echo "gamma 1x-trained fx $(G fx1x) irr $(G irr1x)"
pool test_policy env EDGE_ARM=policy $PY eval/edge_filter.py run t1x_policy 75000 1200 16
pool test_irr1 env EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$(G irr1x) $PY eval/edge_filter.py run t1x_irr1 75000 1200 6
pool test_fx1 env EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$(G fx1x) $PY eval/edge_filter.py run t1x_fx1 75000 1200 6
pool test_uni1 env EDGE_ARM=uni $PY eval/edge_filter.py run t1x_uni1 75000 1200 6
pool test_irr2 env EDGE_LSF=$OLD LSF_OUT=$OLD EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$(G irr) $PY eval/edge_filter.py run t1x_irr2 75000 1200 6
pool test_fx2 env EDGE_LSF=$OLD LSF_OUT=$OLD EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$(G fx) $PY eval/edge_filter.py run t1x_fx2 75000 1200 6
pool test_uni2 env EDGE_LSF=$OLD LSF_OUT=$OLD EDGE_ARM=uni $PY eval/edge_filter.py run t1x_uni2 75000 1200 6
$PY eval/edge1x_analysis.py > results/edge/t1x_analysis.log 2>&1; grep -E "^Q[0-9]=" results/edge/t1x_analysis.log
echo "done $(date)"
