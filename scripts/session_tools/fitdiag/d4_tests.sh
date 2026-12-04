#!/bin/bash
# tests of the long-trained point graph (same as arch_race): fit, falls test, C10g replays A-E + clutter
# usage: d4_tests.sh <model> <log>    smoke: SMOKE=1 D3_TINY=<npz> d4_tests.sh <model> <log>
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; M=$1; L=$2; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
if [ "${SMOKE:-0}" = 1 ]; then export WM_DEV=cpu; EP="140000 1 1"; FIT=$D3_TINY; DMP=$D3_TINY; TAG=wmd4smoke; TO=1500
else EP="140000 12 6"; FIT="$O/held.npz $O/val.npz $O/trainsub3k.npz"; DMP="$O/trainsub3k.npz $O/val.npz $O/held.npz"; TAG=wmd4; TO=5400; fi
[ -f $M ] || { echo "NO_MODEL $M" >> $L; exit 1; }
MA=$M; [ "${M:0:1}" = / ] || MA=/home/corey/wksp/stable_lyap_filters/$M
echo "[$(date '+%F %T')] tests of $M" >> $L
WM_ARCH=pg python3 eval/wm_d3.py fit $M $FIT >> $L 2>&1 || echo FIT_FAILED >> $L
WM_ARCH=pg python3 eval/wm_d3.py damp $M $DMP >> $L 2>&1 || echo DAMP_FAILED >> $L
( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk WM_ARCH=pg WMI3_MODEL=$MA
  timeout $TO python3 -u $W/wmd3_replay.py ${TAG}_replay_pglong $EP >> $L 2>&1 || echo AE_FAILED >> $L
  PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout $TO python3 -u $W/wmd3_replay.py ${TAG}_replayclut_pglong $EP >> $L 2>&1 || echo CLUT_FAILED >> $L )
echo "[$(date '+%F %T')] D4_TESTS_DONE" >> $L
