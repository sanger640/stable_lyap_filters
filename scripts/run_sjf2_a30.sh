#!/bin/bash
# option a with 30-action imagined rollouts (6 s) in SAC (user 2026-11-15); margin and world model reused
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_LABEL=a JF_HORIZON=30
say() { echo "$* $(date)" >> $L; }
say "sjf2a_h30 start"; ( $PY eval/pnp_sjf2.py sac && $PY eval/pnp_sjf2.py gates && PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2a_h30_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2a_h30_smoke smoke_vs_policy ) >> $R/sjf2a_h30.log 2>&1 && say "sjf2a_h30 done" || say "sjf2a_h30 FAILED"
