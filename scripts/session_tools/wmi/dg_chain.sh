#!/bin/bash
# edit-search diagnostic (pnp_protocol state_filter_v2.wm_gso.edit_search_diagnostic): waits for the task chain (one eval pool at a time)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi; L=results/program_b/wm_gso/site/dg.log
while ! grep -q TASK_DONE results/program_b/wm_gso/task.log; do sleep 60; done
log() { echo "[$(date '+%F %T')] $*" >> $L; }
for LT in "t3 T0 t3" "h05 T1 ABCDE" "k05 T2 ABCDE"; do set -- $LT
  log "start dg_$1"
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk T_TIER=$2 T_ONLY=$1 PNP_LAYOUTS=$3 WM_ARCH=v3 WMI3_MODEL=results/program_b/wm_gso/site/wm_site_$1.pt
    timeout 10800 python3 -u $W/edit_diag.py dg_$1 140000 40 6 >> $L 2>&1 || log FAILED dg_$1 )
done
log DG_DONE
