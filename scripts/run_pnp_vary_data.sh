#!/bin/bash
# scene variation, data: play + gate episodes with random gaps, fork truth for the gate set, camera latents for both
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; export PNP_VARY=1; L=results/pnp/vary/data.log
say() { echo "$* $(date)" >> $L; }
for step in "record playv 110000 200 1" "record gatev 120000 40 0" "truth gatev" "encode playv" "encode gatev"; do
  set -- $step; say "$1 $2 start"
  $PY eval/pnp_vary_data.py "$@" >> results/pnp/vary/data_$1_$2.log 2>&1 || { say "$1 $2 FAILED"; exit 1; }
  say "$1 $2 done"
done
say "data done"
