#!/bin/bash
# option b (1.5 cm), checked once per chunk only (user 2026-11-15); waits for the SAC run (pid 3364818)
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_LABEL=b JF_MAX_STEP=0.015 JF_CHECK=chunk
say() { echo "$* $(date)" >> $L; }
while kill -0 3364818 2>/dev/null; do sleep 20; done
[ -f results/program_b/pnp_vary_state/value_sjf2b_s15.pt ] || { say "sjf2b_s15 sac FAILED"; exit 1; }
say "sjf2b_s15_c8 start"; ( $PY eval/pnp_sjf2.py gates && PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2b_s15_c8_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2b_s15_c8_smoke smoke_vs_policy ) >> $R/sjf2b_s15_c8.log 2>&1 && say "sjf2b_s15_c8 done" || say "sjf2b_s15_c8 FAILED"
