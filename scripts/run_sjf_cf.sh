#!/bin/bash
# edit analysis for option a (user 2026-11-15): record edits, counterfactual copies, edit directions
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/vary/state; L=$R/chain2.log; export PNP_VARY=1 JF_LABEL=a
say() { echo "$* $(date)" >> $L; }
say "cf start"; ( $PY eval/pnp_sjf_cf.py record && $PY eval/pnp_sjf_cf.py cf && $PY eval/pnp_sjf_cf.py dirs ) >> $R/sjf2a_cf.log 2>&1 && say "cf done" || say "cf FAILED"
