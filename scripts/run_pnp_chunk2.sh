#!/bin/bash
# PNP5 stage 1 amendment 8: per-copy labels -> train -> M1 -> M2 (per layout) -> smoke -> registered test. Stops at a failed gate.
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; L=results/pnp/percopy_chain.log
say() { echo "$* $(date)" >> $L; }
step() { say "$N start"; "$@" >> results/pnp/percopy_$N.log 2>&1 || { say "$N FAILED"; exit 1; }; say "$N done"; }
ok() { [ "$($PY -c "import json;print(json.load(open('results/pnp/$1'))['$2'])")" = "True" ]; }
N=labels;   PNP_CPU_WORKERS=31 step $PY eval/pnp_chunk2.py labels
N=train;    step $PY eval/pnp_chunk2.py train
N=mgate;    step $PY eval/pnp_chunk2.py mgate
ok percopy_mgate.json M1 || { say "M1 FAIL: stop"; exit 0; }
N=editgate; PNP_CPU_WORKERS=30 step $PY eval/pnp_chunk2.py editgate
ok percopy_editgate.json M2 || { say "M2 FAIL: stop"; exit 0; }
N=smoke_policy; PNP_ARM=policy step $PY eval/pnp_chunk2.py run percopy_smoke_policy 91000 60 24
N=smoke_filter; PNP_ARM=chunk  step $PY eval/pnp_chunk2.py run percopy_smoke_filter 91000 60 6
N=smoke_compare; step $PY eval/pnp_chunk2.py compare percopy_smoke_policy percopy_smoke_filter percopy_smoke
$PY -c "
import json,sys; d=json.load(open('results/pnp/percopy_smoke.json'))['pooled']
sys.exit(0 if d['filter']['fail']<=d['policy']['fail'] and d['success_diff_pp']>-10 else 1)" || { say "smoke NO-GO: stop"; exit 0; }
say "smoke GO"
N=test_policy; PNP_ARM=policy step $PY eval/pnp_chunk2.py run percopy_test_policy 92000 300 24
N=test_filter; PNP_ARM=chunk  step $PY eval/pnp_chunk2.py run percopy_test_filter 92000 300 6
N=test_compare; step $PY eval/pnp_chunk2.py compare percopy_test_policy percopy_test_filter percopy_test
say "chain done"
