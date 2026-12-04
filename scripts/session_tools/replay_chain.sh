#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk
L=results/program_b/wm_diag/replay_chain.log; : > $L; D=results/program_b/wm_diag
for m in err123m err12s; do
  WMI_MODEL=$D/wm_$m.pt timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_replay.py wmi_replay_$m 140000 12 6 >> $L 2>&1 || echo "REPLAY_${m}_FAILED" >> $L
  WMI_MODEL=$D/wm_$m.pt PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi_replay.py wmi_replayclut_$m 140000 12 6 >> $L 2>&1 || echo "REPLAYCLUT_${m}_FAILED" >> $L
  echo "REPLAY_${m}_DONE" >> $L
done
echo CHAIN_DONE >> $L
