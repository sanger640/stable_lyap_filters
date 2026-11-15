#!/bin/bash
# state-first filter v2 (critic Q at the policy's move + object-relative waypoints): world model, gate, arms a and b in parallel
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1
say() { echo "$* $(date)" >> $L; }
[ -f $R/wm2.done ] || { say "wm start"; $PY eval/pnp_sjf2.py wm >> $R/wm2.log 2>&1 || { say "wm FAILED"; exit 1; }; touch $R/wm2.done; say "wm done"; }
$PY eval/pnp_sjf2.py wgate >> $R/wgate2.log 2>&1; say "wgate $(tail -n 1 $R/wgate2.log | cut -c1-200)"
arm() { ( export JF_LABEL=$1; say "sjf2$1 start"; $PY eval/pnp_sjf2.py margin && $PY eval/pnp_sjf2.py sac && $PY eval/pnp_sjf2.py gates && PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2$1_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2$1_smoke smoke_vs_policy ) >> $R/sjf2$1.log 2>&1 && say "sjf2$1 done" || say "sjf2$1 FAILED"; }
arm a & arm b & wait
say "chain done"
