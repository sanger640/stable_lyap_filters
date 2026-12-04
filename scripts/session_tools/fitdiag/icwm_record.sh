#!/bin/bash
# in-context world model training data (pnp_protocol state_filter_v2.wm_gso.in_context_wm): measure, generate 500 + 500 scenes, record 20 episodes each
cd /home/corey/wksp/stable_lyap_filters; export PNP_VARY=1 PNP_NOBJ=8 MUJOCO_GL=egl; unset ICWM_OUT
O=results/program_b/wm_gso/icwm; mkdir -p $O; L=$O/record.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
log measure; python3 -u eval/icwm_scenes.py measure >> $L 2>&1 || { log FAILED measure; exit 1; }
log gen; python3 -u eval/icwm_scenes.py gen >> $L 2>&1 || { log FAILED gen; exit 1; }
log record; python3 -u eval/icwm_scenes.py record 20 10 >> $L 2>&1 || { log FAILED record; exit 1; }
log ICWM_RECORD_DONE
