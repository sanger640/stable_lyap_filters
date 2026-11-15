#!/bin/bash
# option a with the SAC discount annealed to 0.99 (user 2026-11-15): critic, gates, offline edit tests, closed loop for Adam and min-norm line search
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99
say() { echo "$* $(date)" >> $L; }
say "g99 start"
( $PY eval/pnp_sjf2.py sac && $PY eval/pnp_sjf2.py gates ) >> $R/sjf2a_g99.log 2>&1 || { say "g99 sac/gates FAILED"; exit 1; }; say "g99 critic + gates done"
$PY eval/pnp_sjf_mn_offline.py >> $R/sjf2a_g99_offline.log 2>&1 && JF_EDIT=minnorm_ls JF_MN_GAP=hard $PY eval/pnp_sjf_mn_offline.py >> $R/sjf2a_g99_offline.log 2>&1 || { say "g99 offline FAILED"; exit 1; }; say "g99 offline done"
( PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2a_g99_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2a_g99_smoke smoke_vs_policy ) >> $R/sjf2a_g99.log 2>&1 && say "g99 adam closed loop done" || say "g99 adam closed loop FAILED"
( export JF_EDIT=minnorm_ls JF_MN_GAP=hard; PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2a_g99_mnlsh_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2a_g99_mnlsh_smoke smoke_vs_policy ) >> $R/sjf2a_g99_mnlsh.log 2>&1 && say "g99 mnlsh closed loop done" || say "g99 mnlsh closed loop FAILED"
say "g99 chain done"
