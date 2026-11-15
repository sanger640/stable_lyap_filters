#!/bin/bash
# option b (1.5 cm), per chunk, threshold Q > 0 (user 2026-11-15); reuses the trained models
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_LABEL=b JF_MAX_STEP=0.015 JF_CHECK=chunk JF_THR=zero
say() { echo "$* $(date)" >> $L; }
say "sjf2b_s15_c8_q0 start"; ( $PY eval/pnp_sjf2.py gates && PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2b_s15_c8_q0_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2b_s15_c8_q0_smoke smoke_vs_policy ) >> $R/sjf2b_s15_c8_q0.log 2>&1 && say "sjf2b_s15_c8_q0 done" || say "sjf2b_s15_c8_q0 FAILED"
