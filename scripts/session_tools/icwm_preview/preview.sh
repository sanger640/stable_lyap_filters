#!/bin/bash
# Preview (NOT the registered test): the 12k-step preview model, offline on 4 site layouts' held-out windows; context 10 / 180 episodes vs codes zeroed vs v3
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1
S=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/icwm_preview; SD=results/program_b/wm_gso/site; L=$S/preview.log
until grep -q "^RC" $S/train.log; do sleep 10; done
M=$S/wm_icwm_prev.pt; [ -f $M ] || M=$(ls -t $S/wm_icwm_prev_s*.pt | head -1); echo "model $M" >> $L
WM_ARCH=icwm python3 eval/wm_icwm_bake.py nocontext $M $S/nc.pt >> $L 2>&1
for LY in t3 h05 k03 k05; do
  for N in 10 180; do WM_ARCH=icwm python3 eval/wm_icwm_bake.py bake $M $SD/${LY}_play.npz $N $S/p_${LY}_e$N.pt >> $L 2>&1; done
  for B in $S/p_${LY}_e10.pt $S/p_${LY}_e180.pt $S/nc.pt; do echo "== $LY $(basename $B)" >> $L; WM_ARCH=icwm python3 eval/wm_icwm_bake.py fit $B $SD/${LY}_held.npz 2>/dev/null | tail -1 >> $L; done
  echo "== $LY v3" >> $L; python3 -c "import sys,json; sys.path.insert(0,'eval'); import wm_v3 as W3; print(json.dumps(W3.fit('results/program_b/wm_gso/wm_v3.pt','$SD/${LY}_held.npz')))" 2>/dev/null | tail -1 >> $L
done
echo PREVIEW_DONE >> $L
