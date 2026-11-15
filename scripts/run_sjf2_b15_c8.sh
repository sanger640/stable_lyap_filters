#!/bin/bash
# option b (1.5 cm) checked once per chunk (0.8 s), same trained models as the every-0.2 s run (user 2026-11-15: test both)
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_LABEL=b JF_MAX_STEP=0.015
say() { echo "$* $(date)" >> $L; }
until tail -n 1 $L | grep -q "sjf2b_s15 done\|sjf2b_s15 FAILED"; do sleep 30; done
tail -n 1 $L | grep -q FAILED && exit 1
say "sjf2b_s15_c8 start"; ( export JF_CHECK=chunk; PNP_ARM=chunk $PY eval/pnp_sjf2.py run vary_sjf2b_s15_c8_smoke 130000 60 6 && $PY eval/pnp_sjf2.py compare vary_smoke_policy vary_sjf2b_s15_c8_smoke smoke_vs_policy ) >> $R/sjf2b_s15_c8.log 2>&1 && say "sjf2b_s15_c8 done" || say "sjf2b_s15_c8 FAILED"
