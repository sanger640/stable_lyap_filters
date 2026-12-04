#!/bin/bash
# world model v3 (hand predicted, imagination without physics stepping): pnp_protocol state_filter_v2 wm_gso.hand_in_wm
# waits for the targeted-data chain's round-1 tests, stops that chain before round 2 (one GPU job at a time), then trains + tests v3
cd /home/corey/wksp/stable_lyap_filters
O=results/program_b/wm_gso; A=$O/a2_chain.log; L=$O/v3_chain.log; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
until grep -E -q "ROUND1_DONE|_FAILED" $A; do sleep 60; done
kill 3754924 3754923 2>/dev/null; sleep 5; pkill -f "[w]mi_collect.py a2r2" ; sleep 10; pkill -9 -f "[w]mi_collect.py a2r2"
echo "[$(date '+%F %T')] targeted-data chain stopped after round 1 ($(grep -E -o 'ROUND1_DONE|[A-Z0-9_]+_FAILED' $A | tail -1))" > $L
while pgrep -f "[w]m_v2.py train|[w]mi2_replay.py|[w]mi_collect.py" >/dev/null; do sleep 30; done
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
python3 eval/wm_v3.py train $O/wm_v3.pt 320000 $O/bundles500k.npz >> $L 2>&1 || { echo TRAIN_FAILED >> $L; exit 1; }
python3 eval/wm_v3.py fit $O/wm_v3.pt $O/held.npz $O/val.npz $O/trainsub3k.npz >> $L 2>&1 || echo FIT_FAILED >> $L
( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk WMI3_MODEL=/home/corey/wksp/stable_lyap_filters/$O/wm_v3.pt
  timeout 5400 python3 -u $W/wmi3_replay.py wmi3_replay_wm_v3 140000 12 6 >> $L 2>&1 || echo AE_FAILED >> $L
  PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 5400 python3 -u $W/wmi3_replay.py wmi3_replayclut_wm_v3 140000 12 6 >> $L 2>&1 || echo CLUT_FAILED >> $L )
echo V3_DONE >> $L
