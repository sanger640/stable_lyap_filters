#!/bin/bash
# KONE1 stage 2 (results/edge/edge_protocol.json kone1_stage2): edge stage 2 rebuilt on model_EDGE_K1 (1 future per start).
# Single-process steps now; the ensemble, values and test pools wait for the POUR stage2_irr chain (one GPU pool at a time).
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
K1=$(pwd)/results/program_b/edge_k1
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 IRRM_NSI=1 EDGE_V1=$K1 EDGE_WM_V1=$K1 EDGE_WM_NAME=EDGE_K1 \
  EDGE_RESULTS=$(pwd)/results/edge/k1 EDGE_RESETS_N=3000 EDGE_K=1 EDGE_N_TRAIN=24000 EDGE_N_VAL=300 EDGE_VAL_FROM=71040
L=results/edge/k1/s2; mkdir -p $L
[ -e $K1/runs/cal ] || ln -s ../../edge_v1/runs/cal $K1/runs/cal
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; tail -5 $L/$name.log; exit 1; }; echo "$name done $(date)"; }
echo "start $(date)"
step resets $PY eval/edge_value.py resets
step lfmargin $PY eval/edge_value.py lfmargin
step thr $PY eval/edge_value.py thr
step labels $PY eval/edge_value.py labels
step held $PY eval/edge_value.py held
step margin env IRRM_NSI_MODE=flat $PY eval/edge_value.py margin
step irr_margin $PY eval/edge_value.py irr_margin
while pgrep -f "[r]un_pour2_irr.sh" >/dev/null; do sleep 120; done
step fall $PY eval/edge_value.py fall
step unisafe_data $PY eval/edge_value.py unisafe_data
step ens $PY eval/edge_value.py ens
step value_fx $PY eval/edge_value.py value
step value_irr $PY eval/edge_value.py value_irr
step value_uni $PY eval/edge_value.py unisafe
for v in value_ensif16.pt value_eirr16.pt value_eunisafe.pt; do step vgate_$v $PY eval/edge_value.py vgate $v; done
step calib_fx $PY eval/edge_filter.py calib k1fx value_ensif16.pt
step calib_irr $PY eval/edge_filter.py calib k1irr value_eirr16.pt
GFX=$(grep -oP '^GAMMA=\K.*' $L/calib_fx.log); GIRR=$(grep -oP '^GAMMA=\K.*' $L/calib_irr.log); echo "gamma fx $GFX irr $GIRR"
step test_fx env EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=$GFX $PY eval/edge_filter.py run test_k1fx 66000 600 6
step test_irr env EDGE_ARM=lfc LSF_VALUE_NAME=value_eirr16.pt LSF_CBF_GAMMA=$GIRR $PY eval/edge_filter.py run test_k1irr 66000 600 6
step test_uni env EDGE_ARM=uni $PY eval/edge_filter.py run test_k1uni 66000 600 6
$PY eval/kone1_analysis.py > results/edge/kone1_stage2_analysis.log 2>&1; grep -E "^H[0-9]=" results/edge/kone1_stage2_analysis.log
echo "done $(date)"
