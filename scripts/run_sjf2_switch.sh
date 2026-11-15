#!/bin/bash
# switch baseline (no edit; the safety actor takes over when Q(s, policy move) <= 0), same trained models, after the v2 chain
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_MODE=switch JF_EPS=0
say() { echo "$* $(date)" >> $L; }
until tail -n 1 $L | grep -q "chain done"; do sleep 30; done
sw() { ( export JF_LABEL=$1; PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2$1_switch_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2$1_switch_smoke smoke_vs_policy ) >> $R/sjf2$1_switch.log 2>&1 && say "switch $1 done" || say "switch $1 FAILED"; }
sw a & sw b & wait
say "switch done"
