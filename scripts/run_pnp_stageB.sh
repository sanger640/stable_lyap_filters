#!/bin/bash
# PNP5 stage B: value -> gate V -> M2 -> smoke -> registered test (policy, margin-only, stage B). Stops at a failed gate.
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/stageB; mkdir -p $R; L=$R/chain.log
say() { echo "$* $(date)" >> $L; }
step() { say "$N start"; "$@" >> $R/$N.log 2>&1 || { say "$N FAILED"; exit 1; }; say "$N done"; }
ok() { [ "$($PY -c "import json;print(json.load(open('$R/$1'))['$2'])")" = "True" ]; }
N=value;    step $PY eval/pnp_chunkB.py value
N=vgate;    step $PY eval/pnp_chunkB.py vgate
ok vgate.json V_GATE || { say "gate V FAIL: stop"; exit 0; }
N=editgate; PNP_CPU_WORKERS=30 step $PY eval/pnp_chunkB.py editgate
ok editgate.json M2 || { say "M2 FAIL: stop"; exit 0; }
N=smoke_policy; PNP_ARM=policy step $PY eval/pnp_chunkB.py run stageB_smoke_policy 93000 60 24
N=smoke_filter; PNP_ARM=chunk  step $PY eval/pnp_chunkB.py run stageB_smoke_filter 93000 60 6
N=smoke_compare; step $PY eval/pnp_chunkB.py compare stageB_smoke_policy stageB_smoke_filter smoke
$PY -c "
import json,sys; d=json.load(open('$R/smoke.json'))['pooled']
sys.exit(0 if d['filter']['fail']<=d['policy']['fail'] and d['success_diff_pp']>-10 else 1)" || { say "smoke NO-GO: stop"; exit 0; }
say "smoke GO"
N=test_policy; PNP_ARM=policy step $PY eval/pnp_chunkB.py run stageB_test_policy 94000 300 24
N=test_stageB; PNP_ARM=chunk  step $PY eval/pnp_chunkB.py run stageB_test_filter 94000 300 6
N=test_margin_only; PNP_ARM=chunk step $PY eval/pnp_chunk.py run stageB_test_margin_only 94000 300 6
N=cmp_vs_policy;      step $PY eval/pnp_chunkB.py compare stageB_test_policy stageB_test_filter test_vs_policy
N=cmp_margin_only;    step $PY eval/pnp_chunkB.py compare stageB_test_policy stageB_test_margin_only test_margin_only_vs_policy
N=cmp_vs_margin_only; step $PY eval/pnp_chunkB.py compare stageB_test_margin_only stageB_test_filter test_vs_margin_only
say "chain done"
