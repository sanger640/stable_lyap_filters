#!/bin/bash
# edit-in-the-loop with the jump / line search inside training (user 2026-11-15); each critic tested with its own edit
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_ADV=1 JF_MN_GAP=hard
say() { echo "$* $(date)" >> $L; }
one() { ( export JF_ADV_EDIT=$1 JF_EDIT=$1; T=$($PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
  $PY eval/pnp_sjf2.py sac && $PY eval/pnp_sjf2.py gates && echo "$T critic done" ) >> $R/sjf2a_advown_$1.log 2>&1; }
say "advown start"; one minnorm & P1=$!; one minnorm_ls & P2=$!; wait $P1 || say "advown minnorm critic FAILED"; wait $P2 || say "advown minnorm_ls critic FAILED"; say "advown critics done"
for e in minnorm minnorm_ls; do
  ( export JF_ADV_EDIT=$e JF_EDIT=$e; $PY eval/pnp_sjf_mn_offline.py ) >> $R/sjf2a_advown_$e.log 2>&1 || say "advown offline $e FAILED"
done; say "advown offline done"
for e in minnorm minnorm_ls; do
  ( export JF_ADV_EDIT=$e JF_EDIT=$e PNP_ARM=chunk; T=$($PY -c "import sys;sys.path.insert(0,'eval');import pnp_sjf2 as V;print(V.TAG)" 2>/dev/null | tail -n 1)
    $PY eval/pnp_sjf2.py run vary_${T}_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy && echo "closed loop $T done" ) >> $R/sjf2a_advown_$e.log 2>&1 && say "advown closed loop $e done" || say "advown closed loop $e FAILED"
done; say "advown chain done"
