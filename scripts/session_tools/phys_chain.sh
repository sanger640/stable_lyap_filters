#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
until grep -q "CHAIN_DONE" results/program_b/wm_gso/shadow2_chain.log; do sleep 60; done
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; L=$O/phys_chain.log; : > $L
python3 eval/wm_v2phys.py train $O/wm_v2p.pt 80000 $O/bundles50k.npz >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
python3 eval/wm_v2.py fit $O/wm_v2p.pt $O/held.npz $O/val.npz >> $L 2>&1 || echo FIT_FAILED >> $L
python3 /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/thr_curve.py $O/wm_v2p.pt $O/val.npz $O/held.npz >> $L 2>&1 || echo THR_FAILED >> $L
python3 eval/wm_v2phys.py pen $O/wm_v2.pt $O/held.npz >> $L 2>&1; python3 eval/wm_v2phys.py pen $O/wm_v2p.pt $O/held.npz >> $L 2>&1
echo OFFLINE_DONE >> $L
source scripts/best_filter_env.sh
export JF_SUFFIX=_C10g PNP_ARM=chunk WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/$O/wm_v2p.pt
timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi2_replay.py wmi2_replay_v2p 140000 12 6 >> $L 2>&1 || echo AE_FAILED >> $L
PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 3600 python3 -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi/wmi2_replay.py wmi2_replayclut_v2p 140000 12 6 >> $L 2>&1 || echo CLUT_FAILED >> $L
echo CHAIN_DONE >> $L
