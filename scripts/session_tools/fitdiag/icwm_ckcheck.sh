#!/bin/bash
# Early read on the real in-context training (monitoring only, not the registered test): at each checkpoint, bake 10-episode context on
# t3 h05 k03 k05 + codes zeroed, offline fit on <L>_held.npz, on CPU (the GPU is training). -> results/program_b/wm_gso/icwm/ckcheck/ckcheck.log
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 WM_DEV=cpu OMP_NUM_THREADS=4
O=results/program_b/wm_gso/icwm; D=$O/ckcheck; SD=results/program_b/wm_gso/site; mkdir -p $D; L=$D/ckcheck.log; done_=""
while true; do
  for CK in $(grep "^CK " $O/train.log 2>/dev/null | awk '{print $3}'); do
    case " $done_ " in *" $CK "*) continue;; esac; done_="$done_ $CK"; T=$(basename $CK .pt)
    echo "[$(date '+%F %T')] checkpoint $T" >> $L
    WM_ARCH=icwm python3 eval/wm_icwm_bake.py nocontext $CK $D/${T}_nc.pt >> $L 2>&1
    for LY in t3 h05 k03 k05; do
      WM_ARCH=icwm python3 eval/wm_icwm_bake.py bake $CK $SD/${LY}_play.npz 10 $D/${T}_${LY}_e10.pt >> $L 2>&1
      for B in $D/${T}_${LY}_e10.pt $D/${T}_nc.pt; do echo "== $LY $(basename $B)" >> $L; WM_ARCH=icwm python3 eval/wm_icwm_bake.py fit $B $SD/${LY}_held.npz 2>/dev/null | tail -1 >> $L; done
    done
  done
  grep -q "ICWM_TRAIN_DONE\|FAILED" $O/train.log 2>/dev/null && { echo CKCHECK_END >> $L; exit 0; }
  sleep 120
done
