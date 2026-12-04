#!/bin/bash
# Site specialisation, CPU part (pnp_protocol state_filter_v2.wm_gso.site_specialisation): record on-site data for t3, h28, k03, then
# the policy / simulator-copies / v3 arms on seeds 140000-140099 of each layout. One pool at a time.
# Real: site_cpu.sh     Smoke: SMOKE=1 site_cpu.sh  (2 episodes recorded into a scratch dir, 1 test seed, 2 procs, tags sitesmoke_*)
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl JF_SUFFIX=_C10g
W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; L=$O/site/site_cpu.log; V3=$O/wm_v3.pt; mkdir -p $O/site
if [ "${SMOKE:-0}" = 1 ]; then NREC=2; NT=1; PR=2; RP=2; TG=sitesmoke; L=$O/site/site_smoke.log; TO=1800
else NREC=200; NT=100; PR=6; RP=8; TG=site; TO=14400; fi
tier() { case $1 in t*) echo T0;; h*) echo T1;; k*) echo T2;; esac; }
for LY in t3 h28 k03; do
  echo "[$(date '+%F %T')] record $LY ($NREC episodes)" >> $L
  if [ "${SMOKE:-0}" = 1 ]; then
    SITE_LAYOUT=$LY timeout $TO python3 -u -c "
import sys; sys.path.insert(0,'eval'); import wm_site as WS; from pathlib import Path
WS.OUT = Path('/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/site_smoke2'); WS.record('$LY', 390000, $NREC, $RP)" >> $L 2>&1 || echo "FAILED record $LY" >> $L
  else
    SITE_LAYOUT=$LY timeout $TO python3 -u eval/wm_site.py record $LY 300000 $NREC $RP >> $L 2>&1 || echo "FAILED record $LY" >> $L
  fi
done
arm() { local ly=$1 nm=$2; shift 2
  echo "[$(date '+%F %T')] start ${TG}_${ly}_${nm}" >> $L
  env T_TIER=$(tier $ly) T_ONLY=$ly PNP_LAYOUTS=$( [ $(tier $ly) = T0 ] && echo $ly || echo ABCDE ) "$@" timeout $TO python3 -u $W/wmt_replay.py ${TG}_${ly}_${nm} 140000 $NT $PR >> $L 2>&1 || echo "FAILED ${ly}_${nm}" >> $L; }
for LY in t3 h28 k03; do
  arm $LY policy PNP_ARM=policy
  arm $LY c10g   PNP_ARM=chunk
  arm $LY v3     PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$V3
done
[ "${SMOKE:-0}" = 1 ] && arm k03 spec PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/site_smoke/wm_site_k03.pt
echo "[$(date '+%F %T')] SITE_CPU_DONE" >> $L
