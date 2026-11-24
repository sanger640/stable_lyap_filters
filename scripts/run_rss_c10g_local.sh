#!/bin/bash
# The RSS C10g batch (pnp_protocol rss_batch_c10g + pos_noise_check) run locally while Nibi is down (planned outage 2026-11-24 08:00 to
# 11-25 16:00 EST; its running jobs were terminated). Local GPU path (RSS_DEVICE=cuda), so every arm is paired with the LOCAL reference
# vary_{fresh,clut}_C10g, never with the cluster's rss_*_c10g (local vs cluster outcomes agree on ~98% of episodes, but the failure sets differ).
# Tags rssl_* (local). Waits for the BC run (PID in $1) first. One 16-worker pool at a time; stall watchdog 20 min; resumes by episode.
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/rss_c10g_local.log; PY=/home/corey/wksp/dp_venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 60; done
source scripts/best_filter_env.sh; export MUJOCO_GL=egl PNP_NOBJ=8 PNP_ARM=chunk JF_SUFFIX=_C10g
run() {  # tag layouts env...
  T=$1; LY=$2; shift 2; F=$R/rollouts/$T.jsonl
  env PNP_LAYOUTS=$LY "$@" $PY eval/pnp_rss.py run $T 140000 200 16 >> $L 2>&1 &
  P=$!; last=0; idle=0
  while kill -0 $P 2>/dev/null; do
    sleep 60; n=$(wc -l < $F 2>/dev/null || echo 0)
    if [ "$n" -gt "$last" ]; then last=$n; idle=0; else idle=$((idle + 1)); fi
    if [ $idle -ge 20 ]; then echo "STALL $T at $n episodes $(date)" >> $L; pkill -P $P; kill $P; fi
  done
  echo "$T finished with $(wc -l < $F) episodes $(date)" >> $L
}
arm() { run rssl_fresh_c10g_$1 ABCDE "${@:2}"; run rssl_clut_c10g_$1 t0,t1,t2,t3,t4 "${@:2}"; }
arm fric0.5 RSS_IMAG_FRIC=0.5
arm mass2 RSS_IMAG_MASS=2
arm fric2 RSS_IMAG_FRIC=2
arm mass0.5 RSS_IMAG_MASS=0.5
arm pos1cm_nb RSS_IMAG_POS=0.01 RSS_IMAG_POS_NB=1
arm pos2cm_nb RSS_IMAG_POS=0.02 RSS_IMAG_POS_NB=1
arm height0.8 RSS_IMAG_HEIGHT=0.8
arm height1.2 RSS_IMAG_HEIGHT=1.2
arm dt4 RSS_IMAG_DT=4
arm criticonly RSS_CRITIC_ONLY=1
arm always RSS_ALWAYS=1
arm aggmaj RSS_AGG=majority
arm aggsplit RSS_AGG=split
arm copies2 RSS_COPIES=2
arm copies4 RSS_COPIES=4
arm copies16 RSS_COPIES=16
echo "batch done $(date)" >> $L
