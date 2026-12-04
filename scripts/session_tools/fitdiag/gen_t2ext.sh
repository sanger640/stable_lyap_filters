#!/bin/bash
# T2 extension to 300 episodes per arm (user 2026-12-01; pnp_protocol generalisation_test "T2 extension"). Waits for gen_chain.sh ($1).
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl JF_SUFFIX=_C10g
W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; L=$O/gen/gen_chain.log; V3=$O/wm_v3.pt; PG=$O/d4/wm_pg_long.pt
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 30; done
arm() { local nm=$1; shift
  echo "[$(date '+%F %T')] start T2 ext gt_T2_${nm}" >> $L
  env T_TIER=T2 "$@" timeout 10800 python3 -u $W/wmt_replay.py gt_T2_${nm} 140000 15 12 >> $L 2>&1 || echo "FAILED T2ext_${nm}" >> $L; }
arm policy PNP_ARM=policy
arm c10g   PNP_ARM=chunk
arm v3     PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$V3
arm pg     PNP_ARM=chunk T_WM=1 WM_ARCH=pg WMI3_MODEL=$PG
echo "[$(date '+%F %T')] T2EXT_DONE" >> $L
