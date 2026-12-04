#!/bin/bash
# Generalisation baseline (pnp_protocol state_filter_v2.wm_gso.generalisation_test): T1 v3 / pg; T2 policy / simulator copies / v3 / pg.
# Real:  gen_chain.sh            Smoke: SMOKE=1 gen_chain.sh   (2 layouts per tier, 1 seed, 2 procs, tags gtsmoke_*)
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl JF_SUFFIX=_C10g
W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; L=$O/gen/gen_chain.log
V3=$O/wm_v3.pt; PG=$O/d4/wm_pg_long.pt
if [ "${SMOKE:-0}" = 1 ]; then export T_NLAY=2; N1=1; N2=1; PR=2; TG=gtsmoke; L=$O/gen/gen_smoke.log; TO=1800
else N1=4; N2=5; PR=12; TG=gt; TO=10800; fi
[ -f results/pnp/layouts_heldobj.json ] || { echo NO_T2_LAYOUTS >> $L; exit 1; }
arm() {  # $1 tier, $2 name, $3 n seeds, then env assignments
  local t=$1 nm=$2 n=$3; shift 3
  echo "[$(date '+%F %T')] start ${TG}_${t}_${nm}" >> $L
  env T_TIER=$t "$@" timeout $TO python3 -u $W/wmt_replay.py ${TG}_${t}_${nm} 140000 $n $PR >> $L 2>&1 || echo "FAILED ${t}_${nm}" >> $L
}
arm T2 policy $N2 PNP_ARM=policy
arm T2 c10g   $N2 PNP_ARM=chunk
arm T2 v3     $N2 PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$V3
arm T2 pg     $N2 PNP_ARM=chunk T_WM=1 WM_ARCH=pg WMI3_MODEL=$PG
arm T1 v3     $N1 PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$V3
arm T1 pg     $N1 PNP_ARM=chunk T_WM=1 WM_ARCH=pg WMI3_MODEL=$PG
echo "[$(date '+%F %T')] GEN_DONE" >> $L
