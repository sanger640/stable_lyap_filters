#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters

source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk WMI_MODEL=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_diag/wm_err123m.pt
O=results/pnp/videos/wm_sbs; L=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/sbs.log; : > $L
timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_sbs.py $O/ae B:140010:6:2 D:140001:7:2 >> $L 2>&1 || echo SBS_AE_FAILED >> $L
PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 2400 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_sbs.py $O/clut t3:140006:6:2 t2:140004:7:6 >> $L 2>&1 || echo SBS_CLUT_FAILED >> $L
echo SBS_DONE >> $L
