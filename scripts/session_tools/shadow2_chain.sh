#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
export WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso/wm_v2.pt WMI_MODEL=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_diag/wm_err123m.pt
L=results/program_b/wm_gso/shadow2_chain.log; : > $L
for v in 2 1; do
  SHADOW_VER=$v timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_shadow2.py wmish_v${v}_ae 140000 12 6 >> $L 2>&1 || echo "AE_${v}_FAILED" >> $L
  SHADOW_VER=$v PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_shadow2.py wmish_v${v}_clut 140000 12 6 >> $L 2>&1 || echo "CLUT_${v}_FAILED" >> $L
done
echo CHAIN_DONE >> $L
