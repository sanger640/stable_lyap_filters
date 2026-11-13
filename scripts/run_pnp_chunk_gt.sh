#!/bin/bash
# PNP5 stage 1 amendment 10: ground-truth ceiling arm. labels -> margin -> M1, M2 (reported) -> the 92000 test -> comparisons
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; mkdir -p results/pnp/gt; L=results/pnp/gt/chain.log
say() { echo "$* $(date)" >> $L; }
step() { say "$N start"; "$@" >> results/pnp/gt/$N.log 2>&1 || { say "$N FAILED"; exit 1; }; say "$N done"; }
N=labels;   PNP_CPU_WORKERS=31 step $PY eval/pnp_chunk_gt.py labels
N=margin;   step $PY eval/pnp_chunk_gt.py margin
N=mgate;    step $PY eval/pnp_chunk_gt.py mgate
N=editgate; PNP_CPU_WORKERS=30 step $PY eval/pnp_chunk_gt.py editgate
N=test_filter; PNP_ARM=chunk step $PY eval/pnp_chunk_gt.py run gt_test_filter 92000 300 6
N=vs_policy;      step $PY eval/pnp_chunk_gt.py compare percopy_test_policy gt_test_filter gt_vs_policy
N=vs_count_based; step $PY eval/pnp_chunk_gt.py compare a6_on_92000_filter gt_test_filter gt_vs_count_based
say "chain done"
