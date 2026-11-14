#!/bin/bash
# option (a): taxonomy labels on 2-command moves (the Jenga action): the driver's next 2 commands + 3 random 2-command moves + hold
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/jf2; L=$R/chain_labels.log; WP="env -u PYTHONPATH PYTHONNOUSERSITE=1 PNP_VARY=1 /home/corey/wksp/mjwarp_probe/venv/bin/python -B"
say() { echo "$* $(date)" >> $L; }
say "labels2 play start"; $WP eval/warp_label/warp_label.py all --tag playv --error-model replan --move-len 2 --random-moves 3 --out results/program_b/pnp_v1/labels_vary_play_m2 >> $R/labels2_play.log 2>&1 || { say "FAILED"; exit 1; }; say "labels2 play done"
say "labels2 gate start"; $WP eval/warp_label/warp_label.py all --tag gatev --error-model replan --move-len 2 --random-moves 3 --copies 32 --out results/program_b/pnp_v1/labels_vary_gate_m2 >> $R/labels2_gate.log 2>&1 || { say "FAILED"; exit 1; }; say "labels2 gate done"
