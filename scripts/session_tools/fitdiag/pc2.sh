#!/bin/bash
# diagnostic 2 follow-up (after the COM fix: body_sameframe / body_simple cleared): COM conditions + the candidate random draw for the next
# in-context model (per-object COM, +- mass), all 9 layouts x 20 fresh episodes (seeds 330000+), 7 conditions x 8 paired copies
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl PHYSCHECK_CONDS=nominal,nominal_b,com_up,com_down,com_side,draw_com,draw_com_mass
SC=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
export PHYSCHECK_OUT=results/program_b/wm_gso/physcheck/comfix; rm -rf $PHYSCHECK_OUT; mkdir -p $PHYSCHECK_OUT; L=$PHYSCHECK_OUT/pc2.log
for LY in t3 h28 k03 h17 h05 h35 k09 k05 k16; do SITE_LAYOUT=$LY timeout 3600 python3 -u eval/wm_physcheck.py run $LY 330000 20 10 >> $L 2>&1 || echo FAILED $LY >> $L; done
python3 $SC/fitdiag/pc_an.py $PHYSCHECK_OUT $PHYSCHECK_OUT/comfix.json >> $L 2>&1; echo PC2_DONE >> $L
