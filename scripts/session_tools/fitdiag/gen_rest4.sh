#!/bin/bash
# (4-worker copy, 11:50 low-memory stop) Rest of the generalisation baseline after the 2026-12-01 11:28 host OOM (12 T1 workers grew to 6-10 GB each, caching copies of all
# 50 layouts; the end-state training was killed). Same arms and seeds, 6 workers. Waits for the T1 v3 run ($1).
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl JF_SUFFIX=_C10g
W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
O=/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso; L=$O/gen/gen_chain.log; V3=$O/wm_v3.pt; PG=$O/d4/wm_pg_long.pt
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 20; done
arm() { local t=$1 nm=$2 n=$3; shift 3
  echo "[$(date '+%F %T')] start ${t} gt_${t}_${nm} ($n seeds, 4 workers)" >> $L
  env T_TIER=$t "$@" timeout 14400 python3 -u $W/wmt_replay.py gt_${t}_${nm} 140000 $n 4 >> $L 2>&1 || echo "FAILED ${t}_${nm}" >> $L; }
arm T1 v3 4 PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$V3          # resumes: no-op if all 200 are done
arm T1 pg 4 PNP_ARM=chunk T_WM=1 WM_ARCH=pg WMI3_MODEL=$PG
arm T2 policy 15 PNP_ARM=policy
arm T2 c10g   15 PNP_ARM=chunk
arm T2 v3     15 PNP_ARM=chunk T_WM=1 WM_ARCH=v3 WMI3_MODEL=$V3
arm T2 pg     15 PNP_ARM=chunk T_WM=1 WM_ARCH=pg WMI3_MODEL=$PG
echo "[$(date '+%F %T')] GEN_REST_DONE" >> $L
