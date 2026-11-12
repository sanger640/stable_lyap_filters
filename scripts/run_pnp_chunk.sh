#!/bin/bash
# PNP5 stage 1 amendment 5, stage A: labels (already running, pid $1) -> margin -> M1 -> M2 -> 60-episode smoke. Stops at a failed gate.
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; L=results/pnp/chunk_chain.log
say() { echo "$* $(date)" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 30; done
say "labels done ($(ls results/program_b/pnp_v1/labels_chunk | wc -l) files)"
step() { say "$1 start"; shift; "$@" >> results/pnp/chunk_$N.log 2>&1 || { say "$N FAILED"; exit 1; }; say "$N done"; }
N=margin;   step $N $PY eval/pnp_chunk.py margin
N=mgate;    step $N $PY eval/pnp_chunk.py mgate
[ "$($PY -c "import json;print(json.load(open('results/pnp/chunk_mgate.json'))['M1'])")" = "True" ] || { say "M1 FAIL: stop"; exit 0; }
N=editgate; PNP_CPU_WORKERS=30 step $N $PY eval/pnp_chunk.py editgate
[ "$($PY -c "import json;print(json.load(open('results/pnp/chunk_editgate.json'))['M2'])")" = "True" ] || { say "M2 FAIL: stop"; exit 0; }
N=smoke_policy; PNP_ARM=policy step $N $PY eval/pnp_chunk.py run chunk_smoke_policy 89000 60 24
N=smoke_filter; PNP_ARM=chunk  step $N $PY eval/pnp_chunk.py run chunk_smoke_filter 89000 60 6
N=smoke_compare; step $N $PY eval/pnp_chunk.py compare chunk_smoke_policy chunk_smoke_filter chunk_smoke
say "chain done"
