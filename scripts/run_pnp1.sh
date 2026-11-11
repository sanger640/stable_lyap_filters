#!/bin/bash
# PNP5 stage 1 (results/pnp/pnp_protocol.json stage1): one resumable chain, a .done marker per step in $RES/s1.
# record play / gate / calibration episodes (CPU) -> selection -> [CPU side chain in the background: simulator labels, fork truth and
# held-out simulator labels on the gate episodes; no GPU] -> world-model data (GPU pool) -> model_PNP -> gate W (blocking) -> T -> 2 ensemble
# seeds -> HOLD (see below) -> margin -> value -> gates W_fork, M, V -> gamma -> closed-loop test at 1x (expert, filter) -> at 2x (reported) -> analysis.
# One GPU worker pool at a time; the CPU side chain runs beside the data pool and the single-process trainings.
# Smoke tests: PNP_V1 / PNP_RESULTS point at scratch folders, sizes and seeds through the variables below.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 LSF_ALEA_SCALE=1
export PNP_V1=${PNP_V1:-$(pwd)/results/program_b/pnp_v1} PNP_RESULTS=${PNP_RESULTS:-$(pwd)/results/pnp}
PLAY0=${PLAY0:-83000}; N_PLAY=${N_PLAY:-300}; GATE0=${GATE0:-84000}; N_GATE=${N_GATE:-40}; CAL0=${CAL0:-85000}; N_CAL=${N_CAL:-60}
TEST0=${TEST0:-86000}; TEST2X0=${TEST2X0:-87000}; N_TEST=${N_TEST:-300}; FW=${FILTER_WORKERS:-5}
L=$PNP_RESULTS/s1; mkdir -p $L $PNP_V1
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; date +%s > $L/$name.start
  "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; grep -v "EGL\|^\s\|^)" $L/$name.log | tail -5; exit 1; }; echo "$name done $(date)"; }
echo "PNP5 stage 1 start $(date)  data $PNP_V1  results $PNP_RESULTS"
step record_play $PY eval/pnp_wm.py record play $PLAY0 $N_PLAY play
step record_gate $PY eval/pnp_wm.py record gate $GATE0 $N_GATE
step record_cal $PY eval/pnp_wm.py record cal $CAL0 $N_CAL
step select $PY eval/pnp_wm.py select
# CPU side chain (simulator only): labels on the train states, fork truth and held-out labels on the gate episodes
side() { step labels $PY eval/pnp_value.py labels; step truth_gate env PNP_CPU_WORKERS=${PNP_LABEL_WORKERS:-16} $PY eval/pnp_wm.py truth gate; step heldsim $PY eval/pnp_value.py heldsim; }
if [ ! -f $L/heldsim.done ]; then
  if [ -f $L/side.pid ] && kill -0 "$(cat $L/side.pid)" 2>/dev/null; then echo "CPU side chain already running (pid $(cat $L/side.pid))"
  else ( side ) > $L/side.out 2>&1 & echo $! > $L/side.pid; echo "CPU side chain started (pid $!) $(date)"; fi
fi
step data $PY eval/pnp_wm.py data
step train $PY eval/pnp_wm.py train PNP 0
step wgate $PY eval/pnp_wm.py wgate
grep -q "^W_PASS=1" $L/wgate.log || { echo "GATE W FAILED (blocking): model_PNP's open-loop error is not below 0.5 x the copy baseline; chain stopped $(date)"; grep "^W " $L/wgate.log; echo "(the CPU side chain, if still running, is left to finish: its labels do not depend on the model)"; exit 0; }
echo "gate W passed $(date)"
alive() { [ -f $L/side.pid ] && kill -0 "$(cat $L/side.pid)" 2>/dev/null; }
if [ ! -f $L/labels.done ]; then echo "waiting for the simulator labels $(date)"; while [ ! -f $L/labels.done ] && alive; do sleep 60; done; fi
[ -f $L/labels.done ] || { echo "CPU side chain FAILED $(date)"; tail -8 $L/side.out; exit 1; }
step resets $PY eval/pnp_value.py resets
step merge $PY eval/pnp_value.py merge
step thr $PY eval/pnp_value.py thr
echo "T: $(grep -v '^\s' $L/thr.log | tail -1 | cut -c1-400)"
step ens1 $PY eval/pnp_wm.py train PNP_E1 1
step ens2 $PY eval/pnp_wm.py train PNP_E2 2
if [ ! -f $L/heldsim.done ]; then echo "waiting for the CPU side chain $(date)"; while alive; do sleep 60; done; fi
[ -f $L/heldsim.done ] || { echo "CPU side chain FAILED $(date)"; tail -8 $L/side.out; exit 1; }
# T is the registered label-free threshold of the failure set; everything above this line does not depend on it. The chain goes
# on to the margin, value and the closed-loop test (fresh seeds) only once $L/thr.go exists (touch it to proceed as registered).
[ -f $L/thr.go ] || { echo "HOLD after thr $(date): T and the label statistics are in $PNP_RESULTS/irr_thr.json; touch $L/thr.go and rerun this script to continue"; grep -v "^\s" $L/thr.log | tail -2 | cut -c1-600; exit 0; }
step encode_gate $PY eval/pnp_wm.py encode gate
step held $PY eval/pnp_value.py held
step margin $PY eval/pnp_value.py margin
step lfmargin $PY eval/pnp_value.py lfmargin
step value $PY eval/pnp_value.py value
step wfork $PY eval/pnp_wm.py wfork gate
step mgate $PY eval/pnp_value.py mgate
step vgate $PY eval/pnp_value.py vgate
step calib $PY eval/pnp_filter.py calib cal
GAM=$(grep -oP '^GAMMA=\K.*' $L/calib.log); echo "gamma $GAM"
step test_expert env PNP_ARM=policy $PY eval/pnp_filter.py run test_expert $TEST0 $N_TEST 24
step test_filter env PNP_ARM=lfc LSF_CBF_GAMMA=$GAM $PY eval/pnp_filter.py run test_filter $TEST0 $N_TEST $FW
step test_expert_2x env PNP_ARM=policy PNP_NOISE=2 $PY eval/pnp_filter.py run test_expert_2x $TEST2X0 $N_TEST 24
step test_filter_2x env PNP_ARM=lfc PNP_NOISE=2 LSF_CBF_GAMMA=$GAM $PY eval/pnp_filter.py run test_filter_2x $TEST2X0 $N_TEST $FW
step analysis $PY eval/pnp_analysis.py
grep -E "^G[0-9]=" $L/analysis.log
echo "PNP5 stage 1 done $(date)"
