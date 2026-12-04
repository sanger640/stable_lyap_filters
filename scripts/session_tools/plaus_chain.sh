#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
while pgrep -f "[d]ata_chain.sh|[y]aw_chain.sh|[t]iltD_chain.sh" >/dev/null; do sleep 120; done
source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=chunk MUJOCO_GL=egl PNP_VARY=1 WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso/wm_v2.pt
L=results/program_b/wm_gso/plaus_chain.log; : > $L; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
timeout 5400 python3 -u $W/wmi_plaus.py plaus_v2_ae 140000 12 6 >> $L 2>&1 || echo AE_FAILED >> $L
PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 5400 python3 -u $W/wmi_plaus.py plaus_v2_clut 140000 12 6 >> $L 2>&1 || echo CLUT_FAILED >> $L
echo CHAIN_DONE >> $L
