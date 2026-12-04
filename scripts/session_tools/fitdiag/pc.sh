#!/bin/bash
# diagnostic 2 (pnp_protocol in_context_wm 'diagnostic 2: which hidden properties change outcomes (simulator)'): 9 site layouts x 30 fresh
# episodes (seeds 320000+), up to 6 near-object decisions each, 14 conditions x 8 paired copies; one pool at a time (10 workers)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
D=results/program_b/wm_gso/physcheck; mkdir -p $D; L=$D/pc.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
for LY in t3 h28 k03 h17 h05 h35 k09 k05 k16; do
  log "start $LY"; SITE_LAYOUT=$LY timeout 7200 python3 -u eval/wm_physcheck.py run $LY 320000 30 10 >> $L 2>&1 || log FAILED $LY
done
python3 $SC/fitdiag/pc_an.py $D $D/physcheck.json >> $L 2>&1 || log FAILED analysis
log PC_DONE
