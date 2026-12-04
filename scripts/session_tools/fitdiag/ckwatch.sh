#!/bin/bash
# quick early read of the plain-model control: at each plain checkpoint (70k / 140k / 210k steps) bake 'nocontext' and fit offline on the
# 9 site layouts' held windows, next to v1 context-zeroed at the same step (ckcheck/*_nc.pt). CPU, ~2 s per fit. Not a bar; a preview.
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 WM_DEV=cpu OMP_NUM_THREADS=4 WM_ARCH=icwm
O=results/program_b/wm_gso; D=$O/icwm_plain; F=$D/ckfits.txt; V=$O/icwm/ckcheck
fit() { for LY in t3 h28 k03 h17 h05 h35 k09 k05 k16; do echo "FIT $LY $2 $(python3 eval/wm_icwm_bake.py fit $1 $O/site/${LY}_held.npz 2>/dev/null | grep _held | tail -1)" >> $F; done; }
for S in 69983 139966 209949 279932; do fit $V/wm_icwm_s${S}_nc.pt v1nc_s$S; done
for S in 69983 139966 209949; do
  while [ ! -f $D/wm_plain_s$S.pt ]; do sleep 120; done; sleep 30
  python3 eval/wm_icwm_bake.py nocontext $D/wm_plain_s$S.pt $D/plain_s${S}_nc.pt > /dev/null 2>&1
  fit $D/plain_s${S}_nc.pt plain_s$S; echo "CK_FIT_DONE $S $(date)" >> $F
done
