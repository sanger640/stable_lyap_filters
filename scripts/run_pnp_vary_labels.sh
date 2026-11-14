#!/bin/bash
# scene variation: Warp labels with the re-plan error model for the varied play and gate episodes
cd /home/corey/wksp/stable_lyap_filters; L=results/pnp/vary/labels.log; WP="env -u PYTHONPATH PYTHONNOUSERSITE=1 PNP_VARY=1 /home/corey/wksp/mjwarp_probe/venv/bin/python -B"
say() { echo "$* $(date)" >> $L; }
say "gatev start"; $WP eval/warp_label/warp_label.py all --tag gatev --error-model replan --plain --copies 32 --out results/program_b/pnp_v1/labels_vary_gate32 >> results/pnp/vary/labels_gatev.log 2>&1 || { say "gatev FAILED"; exit 1; }; say "gatev done"
say "playv start"; $WP eval/warp_label/warp_label.py all --tag playv --error-model replan --out results/program_b/pnp_v1/labels_vary_play >> results/pnp/vary/labels_playv.log 2>&1 || { say "playv FAILED"; exit 1; }; say "playv done"
