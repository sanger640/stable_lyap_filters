#!/bin/bash
# first look at the Reptile checkpoint o2229 (pnp_protocol wm_learner."first look at checkpoint o2229"), CPU only
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 WM_DEV=cpu OMP_NUM_THREADS=8 WM_ARCH=v3
O=results/program_b/wm_gso; D=$O/learner/first_look; L=$D/first_look.log; MS=$O/learner/wm_meta_o2229.pt
log() { echo "[$(date '+%F %T')] $*" >> $L; }
for LY in k03 h05; do
  for ST in meta v3; do
    [ $ST = meta ] && M0=$MS || M0=$O/wm_v3.pt
    log "adapt $LY from $ST, 10 episodes, 500 steps"
    SITE_LAYOUT=$LY python3 -u eval/wm_adapt.py adapt $LY $M0 $D/ad_${LY}_${ST}_e10_s500.pt 10 500 >> $L 2>&1 || log FAILED adapt_${LY}_$ST
  done
  for M in $MS $D/ad_${LY}_meta_e10_s500.pt $D/ad_${LY}_v3_e10_s500.pt; do
    log "falls + fit $LY $(basename $M)"
    python3 eval/wm_d3.py damp $M $O/site/${LY}_held.npz >> $L 2>&1 || log FAILED damp
    python3 eval/wm_d3.py fit $M $O/site/${LY}_held.npz >> $L 2>&1 || log FAILED fit
  done
done
log FIRST_LOOK_DONE
