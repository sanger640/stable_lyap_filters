#!/bin/bash
# 1000 fresh episodes (user 2026-11-16): seeds 140000-140199 x 5 layouts, the 5 arms of the current chain; trial of 5 episodes per arm first
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
B="PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1"
say() { echo "$* $(date)" >> $L; }
arm() {  # name seeds n workers script envs...
  local name=$1 s0=$2 n=$3 w=$4 script=$5; shift 5
  env $B "$@" PNP_ARM=${ARM:-chunk} $PY $script run vary_${name} $s0 $n $w >> $R/fresh1000.log 2>&1 || { say "fresh $name FAILED"; return 1; }
}
runall() {  # prefix seed0 n
  local p=$1 s0=$2 n=$3
  ARM=policy arm ${p}_policy $s0 $n 16 eval/pnp_sjf2.py || return 1
  arm ${p}_sim41 $s0 $n 16 eval/pnp_sjf2.py JF_SIMCRIT=1 JF_SKIP_LOST=1 || return 1
  arm ${p}_ibe24 $s0 $n 16 eval/pnp_ibe.py JF_SIMCRIT=1 JF_SKIP_LOST=1 JF_FAILV2=1 JF_IBE_EARLY=1 || return 1
  arm ${p}_gripA19 $s0 $n 16 eval/pnp_ibe.py JF_SIMCRIT=1 JF_SKIP_LOST=1 JF_FAILV2=1 JF_GRIP=1 JF_GRIP_KEEP=1 JF_IBE_EARLY=1 || return 1
  arm ${p}_gripchoice15 $s0 $n 16 eval/pnp_ibe.py JF_SIMCRIT=1 JF_SKIP_LOST=1 JF_FAILV2=1 JF_GRIP=1 JF_GRIP_KEEP=1 JF_IBE_EARLY=1 JF_IBE_GRIP=1 || return 1
}
say "fresh1000 trial start"; rm -f $R/rollouts/vary_freshtrial_*.jsonl
runall freshtrial 140000 1 || { say "fresh1000 trial FAILED"; exit 1; }
say "fresh1000 trial ok"; rm -f $R/rollouts/vary_freshtrial_*.jsonl
runall fresh 140000 200 && say "fresh1000 done" || say "fresh1000 FAILED"
