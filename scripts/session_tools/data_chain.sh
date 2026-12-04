#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; L=$O/data_chain.log; : > $L; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
( python3 eval/wm_gso.py bundles 450000 24 train 4 $O/bundles450k_s4.npz > $O/gen450k.log 2>&1 && echo GEN_OK >> $O/gen450k.log || echo GEN_FAILED >> $O/gen450k.log ) &
python3 eval/wm_v2.py train $O/wm_v2_s320.pt 320000 $O/bundles50k.npz >> $L 2>&1 || echo TRAIN_A_FAILED >> $L
for m in wm_v2_s320; do
  python3 eval/wm_v2.py fit $O/$m.pt $O/held.npz $O/val.npz $O/trainsub3k.npz >> $L 2>&1 || echo FIT_FAILED >> $L
  python3 $W/thr_curve.py $O/$m.pt $O/val.npz $O/held.npz >> $L 2>&1; python3 $W/damp_an.py $O/$m.pt $O/held.npz $O/val.npz >> $L 2>&1
done
echo A_OFFLINE_DONE >> $L
wait
grep -q GEN_OK $O/gen450k.log || { echo GEN_FAILED >> $L; exit 1; }
python3 $W/concat.py $O/bundles500k.npz $O/bundles50k.npz $O/bundles450k_s4.npz >> $L 2>&1 || { echo CONCAT_FAILED >> $L; exit 1; }
python3 eval/wm_v2.py train $O/wm_v2_d500.pt 320000 $O/bundles500k.npz >> $L 2>&1 || echo TRAIN_B_FAILED >> $L
for m in wm_v2_d500 wm_v2; do
  python3 eval/wm_v2.py fit $O/$m.pt $O/held.npz $O/val.npz $O/trainsub3k.npz >> $L 2>&1 || echo FIT_FAILED >> $L
done
python3 $W/thr_curve.py $O/wm_v2_d500.pt $O/val.npz $O/held.npz >> $L 2>&1; python3 $W/damp_an.py $O/wm_v2_d500.pt $O/held.npz $O/val.npz >> $L 2>&1
echo OFFLINE_DONE >> $L
source scripts/best_filter_env.sh
export JF_SUFFIX=_C10g PNP_ARM=chunk
for m in wm_v2_s320 wm_v2_d500; do
  [ -f $O/$m.pt ] || continue
  export WMI2_MODEL=/home/corey/wksp/stable_lyap_filters/$O/$m.pt
  timeout 3600 python3 -u $W/wmi2_replay.py wmi2_replay_$m 140000 12 6 >> $L 2>&1 || echo AE_FAILED_$m >> $L
  PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 3600 python3 -u $W/wmi2_replay.py wmi2_replayclut_$m 140000 12 6 >> $L 2>&1 || echo CLUT_FAILED_$m >> $L
done
echo CHAIN_DONE >> $L
