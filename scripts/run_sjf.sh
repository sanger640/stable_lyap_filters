#!/bin/bash
# state-first Jenga filter: wait for the state data, world model + gate, then arms a and b in parallel (margin, SAC, gates, 300 episodes)
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain.log; export PNP_VARY=1
say() { echo "$* $(date)" >> $L; }
until grep -q SDATA_DONE $R/sdata.log; do grep -q Traceback $R/sdata.log && { say "sdata FAILED"; exit 1; }; sleep 20; done; say "state data done"
[ -f $R/wm.done ] || { say "wm start"; $PY eval/pnp_sjf.py wm >> $R/wm.log 2>&1 || { say "wm FAILED"; exit 1; }; touch $R/wm.done; say "wm done"; }
$PY eval/pnp_sjf.py wgate >> $R/wgate.log 2>&1; say "wgate $(tail -n 1 $R/wgate.log | cut -c1-200)"
[ -f $R/policy.done ] || { JF_LABEL=b PNP_ARM=policy $PY eval/pnp_sjf.py run vary_smoke_policy 130000 60 24 >> $R/policy.log 2>&1 && touch $R/policy.done; say "policy done"; }
arm() { ( export JF_LABEL=$1; say "sjf$1 start"; $PY eval/pnp_sjf.py margin && $PY eval/pnp_sjf.py sac && $PY eval/pnp_sjf.py gates && PNP_ARM=chunk $PY eval/pnp_sjf.py run vary_sjf$1_smoke 130000 60 6 && $PY eval/pnp_sjf.py compare vary_smoke_policy vary_sjf$1_smoke smoke_vs_policy ) >> $R/sjf$1.log 2>&1 && say "sjf$1 done" || say "sjf$1 FAILED"; }
arm a & arm b & wait
say "chain done"
