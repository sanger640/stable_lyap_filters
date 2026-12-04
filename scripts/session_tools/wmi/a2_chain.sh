#!/bin/bash
# targeted world-model data, 2 rounds (pnp_protocol state_filter_v2 wm_gso.filter_in_loop_data.build); one eval pool at a time
cd /home/corey/wksp/stable_lyap_filters
while pgrep -f "[c]ombo_chain.sh" >/dev/null; do sleep 120; done
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; L=$O/a2_chain.log; : > $L; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
CL=c000,c001,c002,c003,c004,c005,c006,c007,c008,c009
collect() { # tag model seed0
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk PNP_LAYOUTS=$CL WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/$O/$2.pt
    timeout 28800 python3 -u $W/wmi_collect.py $1 $3 60 10 >> $L 2>&1 ) || { echo "COLLECT_FAILED $1" >> $L; exit 1; }
}
tests() { # model
  python3 eval/wm_v2.py fit $O/$1.pt $O/held.npz $O/val.npz $O/trainsub3k.npz >> $L 2>&1 || echo FIT_FAILED >> $L
  python3 $W/damp_an.py $O/$1.pt $O/held.npz $O/val.npz >> $L 2>&1
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/$O/$1.pt
    timeout 3600 python3 -u $W/wmi2_replay.py wmi2_replay_$1 140000 12 6 >> $L 2>&1 || echo AE_FAILED_$1 >> $L
    PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 3600 python3 -u $W/wmi2_replay.py wmi2_replayclut_$1 140000 12 6 >> $L 2>&1 || echo CLUT_FAILED_$1 >> $L )
}
collect a2r1 wm_v2_d500 300000; echo COLLECT1_DONE >> $L
python3 $W/a2_merge.py $O/pool_a2r1.npz $O/bundles500k.npz $O/a2/a2r1 >> $L 2>&1 || { echo MERGE1_FAILED >> $L; exit 1; }
python3 eval/wm_v2.py train $O/wm_a2r1.pt 320000 $O/pool_a2r1.npz >> $L 2>&1 || { echo TRAIN1_FAILED >> $L; exit 1; }
tests wm_a2r1; echo ROUND1_DONE >> $L
collect a2r2 wm_a2r1 300060; echo COLLECT2_DONE >> $L
python3 $W/a2_merge.py $O/pool_a2r2.npz $O/bundles500k.npz $O/a2/a2r1 $O/a2/a2r2 >> $L 2>&1 || { echo MERGE2_FAILED >> $L; exit 1; }
rm -f $O/pool_a2r1.npz
python3 eval/wm_v2.py train $O/wm_a2r2.pt 320000 $O/pool_a2r2.npz >> $L 2>&1 || { echo TRAIN2_FAILED >> $L; exit 1; }
tests wm_a2r2; echo CHAIN_DONE >> $L
