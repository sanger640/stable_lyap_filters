#!/bin/bash
# POUR stage 2 with the split-test gate waived (results/pour/pour_protocol.json stage2_irr).
# Single-process steps run now; pool steps wait for the EDGE stage-2 and KONE1 chains to exit.
# values (fx = irreversible fragility, irr = plain irreversibility, uni = labelled UNISafe) -> gamma calibration -> 600 paired
# test episodes per arm -> analysis. One GPU pool at a time; CPU pools (spill labels, policy arm) alongside are single-GPU-free.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 IRRM_NSI=1
L=results/pour/s2; mkdir -p $L
# stage2_irr: the stage-1 split-test gate is waived (pour_protocol.json stage2_irr)
echo "stage 2 start $(date)"
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
step resets $PY eval/pour_value.py resets
step lfmargin $PY eval/pour_value.py lfmargin
step thr $PY eval/pour_value.py thr
step labels $PY eval/pour_value.py labels
step held $PY eval/pour_value.py held
step margin env IRRM_NSI_MODE=flat $PY eval/pour_value.py margin
step irr_margin $PY eval/pour_value.py irr_margin
while pgrep -f "[r]un_edge2.sh|[r]un_kone1.sh" >/dev/null; do sleep 120; done
echo "edge chains gone $(date)"
step record_cal $PY eval/pour_wm.py record cal 54000 100
step test_policy env POUR_ARM=policy $PY eval/pour_filter.py run test_policy 55000 600 24
step spill $PY eval/pour_value.py spill
step unisafe_data $PY eval/pour_value.py unisafe_data
step ens $PY eval/pour_value.py ens
step value_fx $PY eval/pour_value.py value
step value_irr $PY eval/pour_value.py value_irr
step value_uni $PY eval/pour_value.py unisafe
for v in value_pnsif16.pt value_pirr16.pt value_punisafe.pt; do step vgate_$v $PY eval/pour_value.py vgate $v; done
step calib_fx $PY eval/pour_filter.py calib fx value_pnsif16.pt
step calib_irr $PY eval/pour_filter.py calib irr value_pirr16.pt
GFX=$(grep -oP '^GAMMA=\K.*' $L/calib_fx.log); GIRR=$(grep -oP '^GAMMA=\K.*' $L/calib_irr.log); echo "gamma fx $GFX irr $GIRR"
step test_fx env POUR_ARM=lfc LSF_VALUE_NAME=value_pnsif16.pt LSF_CBF_GAMMA=$GFX $PY eval/pour_filter.py run test_fx 55000 600 6
step test_irr env POUR_ARM=lfc LSF_VALUE_NAME=value_pirr16.pt LSF_CBF_GAMMA=$GIRR $PY eval/pour_filter.py run test_irr 55000 600 6
step test_uni env POUR_ARM=uni $PY eval/pour_filter.py run test_uni 55000 600 6
$PY eval/pour_analysis.py > results/pour/stage2_analysis.log 2>&1; grep -E "^P[0-9]=" results/pour/stage2_analysis.log
echo "done $(date)"
