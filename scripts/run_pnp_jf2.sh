#!/bin/bash
# faithful Jenga filter on the varied scenes: after the view data / world models and the 2-command labels, four arms
# (label a / b x views steep / steep+side): margin, SAC (20000 updates, go / no-go), gates, 300 closed-loop episodes (seeds 130000+)
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/jf2; L=$R/chain_arms.log; export PNP_VARY=1
say() { echo "$* $(date)" >> $L; }
need() { until [ -f $R/$1 ]; do { tail -n 1 $R/chain.log; } 2>/dev/null | grep -q FAILED && { say "an upstream step FAILED"; exit 1; }; sleep 60; done; }
need wm_gate_steep.done; grep -q "labels2 gate done" $R/chain_labels.log || { say "labels missing"; exit 1; }
say "inputs ready"
[ -f $R/policy.done ] || { JF_LABEL=a JF_VIEWS=steep PNP_ARM=policy $PY eval/pnp_jf2.py run vary_smoke_policy 130000 60 24 >> $R/policy.log 2>&1 && touch $R/policy.done; say "policy run done"; }
for LB in a b; do JF_LABEL=$LB JF_VIEWS=steep $PY eval/pnp_jf2.py labelcheck >> $R/labelcheck.log 2>&1; done
for ARM in "a steep" "b steep" "a steep,side" "b steep,side"; do
  set -- $ARM; [ "$2" = "steep,side" ] && need wm_gate_side.done; T="jf2$1_$(echo $2 | tr ',' '+')"
  ( export JF_LABEL=$1 JF_VIEWS=$2; say "$T start"; $PY eval/pnp_jf2.py margin && $PY eval/pnp_jf2.py sac && $PY eval/pnp_jf2.py gates && PNP_ARM=chunk $PY eval/pnp_jf2.py run vary_${T}_smoke 130000 60 6 && $PY eval/pnp_jf2.py compare vary_smoke_policy vary_${T}_smoke smoke_vs_policy ) >> $R/$T.log 2>&1 || { say "$T FAILED"; continue; }
  say "$T done"
done
say "arms done"
