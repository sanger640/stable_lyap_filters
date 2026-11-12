#!/bin/bash
# PNP5 stage 1 amendment 2: an early single-world-model result before the two extra seeds are trained. Waits for T, checks
# amendment 1's sanity range, pauses the ens1 training, runs the shared steps (same markers as scripts/run_pnp1.sh) and the early
# arm (value without the ensemble term, own gamma, fresh seeds 88000+), then resumes ens1 and releases the registered chain.
cd "$(dirname "$0")/.."
PY=/home/corey/wksp/dp_venv/bin/python
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 IRRM_NL=16 LSF_ALEA_SCALE=1
export PNP_V1=$(pwd)/results/program_b/pnp_v1 PNP_RESULTS=$(pwd)/results/pnp
L=$PNP_RESULTS/s1
step() { local name=$1; shift; [ -f $L/$name.done ] && return; echo "$name start $(date)"; date +%s > $L/$name.start
  "$@" > $L/$name.log 2>&1 && touch $L/$name.done || { echo "$name FAILED $(date)"; grep -v "EGL\|^\s\|^)" $L/$name.log | tail -5; resume; exit 1; }; echo "$name done $(date)"; }
resume() { P=$(pgrep -f "[p]np_wm.py train PNP_E1"); [ -n "$P" ] && kill -CONT $P && echo "ens1 resumed (pid $P) $(date)"; }
echo "early chain waiting for T $(date)"
until [ -f $L/thr.done ] && [ -f $L/heldsim.done ]; do sleep 60; pgrep -f "[r]un_pnp1.sh" >/dev/null || [ -f $L/thr.done ] || { echo "main chain gone before T $(date)"; exit 1; }; done
SH=$($PY -c "import json;print(json.load(open('$PNP_RESULTS/irr_thr.json'))['share_expert_move_above_thr'])")
echo "T ready $(date): share of expert moves above T = $SH"
$PY -c "import sys; sys.exit(0 if 0.01 <= $SH <= 0.60 else 1)" || { echo "SANITY STOP: outside 1%-60%; nothing released $(date)"; exit 0; }
for i in $(seq 60); do P=$(pgrep -f "[p]np_wm.py train PNP_E1"); [ -n "$P" ] && break; sleep 10; done
[ -n "$P" ] && kill -STOP $P && echo "ens1 paused (pid $P) $(date)"
step encode_gate $PY eval/pnp_wm.py encode gate
step held $PY eval/pnp_value.py held
step margin $PY eval/pnp_value.py margin
step lfmargin $PY eval/pnp_value.py lfmargin
step wfork $PY eval/pnp_wm.py wfork gate
step mgate $PY eval/pnp_value.py mgate
export PNP_VALUE=value_pnp_sfi_s1.pt PNP_SFX=_early LSF_UQ=0
step value_early $PY eval/pnp_value.py value
step vgate_early $PY eval/pnp_value.py vgate
step calib_early $PY eval/pnp_filter.py calib cal
GAM=$(grep -oP '^GAMMA=\K.*' $L/calib_early.log); echo "early gamma $GAM"
step test_expert_early env PNP_ARM=policy $PY eval/pnp_filter.py run test_expert_early 88000 300 24
step test_filter_early env PNP_ARM=lfc LSF_CBF_GAMMA=$GAM $PY eval/pnp_filter.py run test_filter_early 88000 300 5
$PY - > $L/analysis_early.log 2>&1 <<'PYEOF'
import json, sys
sys.path[:0] = ["eval", "src"]
import pnp_analysis as A
t = A.test("_early")
out = {"protocol": "results/pnp/pnp_protocol.json stage1_amendment2 (early, one world model, no uncertainty term)", "gates": {"W_fork": A.load("wfork.json"), "M": A.load("mgate.json"), "V_early": A.load("vgate_early.json")},
       "labels": A.load("irr_thr.json"), "calibration": A.load("calib_early.json"), "test_1x_early": t,
       "G1e": t["pooled"]["G1_fewer_failures_p_lt_0.05"] if isinstance(t, dict) else "not run", "G2e": t["pooled"]["G2_success_lower95_gt_-5pp"] if isinstance(t, dict) else "not run"}
(A.RES / "stage1_early_result.json").write_text(json.dumps(out, indent=1) + "\n"); print("G1e=%s G2e=%s" % (out["G1e"], out["G2e"]))
PYEOF
tail -1 $L/analysis_early.log
unset PNP_VALUE PNP_SFX LSF_UQ
resume; touch $L/thr.go; echo "early chain done; registered chain released $(date)"
