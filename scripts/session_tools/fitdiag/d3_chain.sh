#!/bin/bash
# D3 architecture race (pnp_protocol state_filter_v2 wm_gso.arch_race)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; D=$O/d3; mkdir -p $D; L=$D/d3_chain.log; W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
# (D2 already done)
echo "[$(date "+%F %T")] start (relaunch after build() recursion fix)" >> $L
for A in v3 big pg; do WM_ARCH=$A python3 eval/wm_d3.py probe 20 2>&1 | grep -v -i warn | grep "s/step\|param" >> $L || echo PROBE_${A}_FAILED >> $L; done
sv3=$(grep "^v3 s/step" $L | awk '{print $3}'); [ -z "$sv3" ] && { echo NO_V3_PROBE >> $L; exit 1; }
for A in big pg; do
  sa=$(grep "^$A s/step" $L | awk '{print $3}'); [ -z "$sa" ] && { echo ${A}_SKIPPED >> $L; continue; }
  N=$(python3 -c "print(int(320000*$sv3/$sa))"); echo "[$(date '+%F %T')] $A train $N steps (equal wall-clock to v3)" >> $L
  WM_ARCH=$A python3 eval/wm_d3.py train $D/wm_$A.pt $N $O/bundles500k.npz >> $L 2>&1 || { echo TRAIN_${A}_FAILED >> $L; continue; }
  WM_ARCH=$A python3 eval/wm_d3.py fit $D/wm_$A.pt $O/held.npz $O/val.npz $O/trainsub3k.npz >> $L 2>&1 || echo FIT_${A}_FAILED >> $L
  WM_ARCH=$A python3 eval/wm_d3.py damp $D/wm_$A.pt $O/trainsub3k.npz $O/val.npz $O/held.npz >> $L 2>&1 || echo DAMP_${A}_FAILED >> $L
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk WM_ARCH=$A WMI3_MODEL=/home/corey/wksp/stable_lyap_filters/$D/wm_$A.pt
    timeout 5400 python3 -u $W/wmd3_replay.py wmd3_replay_$A 140000 12 6 >> $L 2>&1 || echo AE_${A}_FAILED >> $L
    PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout 5400 python3 -u $W/wmd3_replay.py wmd3_replayclut_$A 140000 12 6 >> $L 2>&1 || echo CLUT_${A}_FAILED >> $L )
  echo "[$(date '+%F %T')] ${A}_DONE" >> $L
done
echo D3_DONE >> $L
