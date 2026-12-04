#!/bin/bash
# data scaling curve (pnp_protocol in_context_wm 'data scaling curve'): n = 250, 500 in parallel, then context-zeroed fits per checkpoint
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 PYTHONWARNINGS=ignore
O=results/program_b/wm_gso; D=$O/icwm_scale; L=$D/scale.log; F=$D/fits.txt; mkdir -p $D
log() { echo "[$(date '+%F %T')] $*" >> $L; }
fit() { for LY in t3 h28 k03 h17 h05 h35 k09 k05 k16; do echo "FIT $LY $2 $(WM_DEV=cpu OMP_NUM_THREADS=4 WM_ARCH=icwm python3 eval/wm_icwm_bake.py fit $1 $O/site/${LY}_held.npz 2>/dev/null | grep _held | tail -1)" >> $F; done; }
log "train n=250, 500"
for N in 250 500; do ( python3 -u eval/wm_icwm_scale.py $N $D/s$N/wm.pt 279932 69983 > $D/train_s$N.log 2>&1 || log FAILED train$N ) & done
for S in 69983 139966 209949 279932; do
  for N in 250 500; do
    f=$D/s$N/wm_s$S.pt; [ $S = 279932 ] && f=$D/s$N/wm.pt
    while [ ! -f $f ] && ! grep -q FAILED $L; do sleep 120; done; grep -q FAILED $L && exit 1; sleep 30
    WM_ARCH=icwm python3 eval/wm_icwm_bake.py nocontext $f $D/s$N/nc_s$S.pt > /dev/null 2>&1 || log FAILED bake$N_$S
    fit $D/s$N/nc_s$S.pt s${N}_s$S
  done; log "fits at step $S done"
done
wait; log SCALE_DONE
