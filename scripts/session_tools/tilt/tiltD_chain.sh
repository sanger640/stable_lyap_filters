#!/bin/bash
# tilt-while-carrying stress test (pnp_protocol state_filter_v2.tilt_carry_stress); before each run, wait while the data test's
# filter replays (an eval pool) are running: one eval pool at a time
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl PNP_VARY=1
L=results/pnp/tiltD_stress.log; export TILT_PROFILE=descent; : > $L
run() { # tag arm layouts seed0 n
  while pgrep -f "[w]mi2_replay.py|[w]mi_plaus.py" >/dev/null; do sleep 60; done
  if [ "$3" = clut ]; then export PNP_LAYOUTS=t0,t1,t2,t3,t4; else unset PNP_LAYOUTS; fi
  PNP_ARM=$2 timeout 7200 python -u eval/pnp_tilt.py run $1 $4 $5 12 >> $L 2>&1 || echo "FAILED $1" >> $L
}
run tiltD_policy_trial policy ae 140000 2; run tiltD_c10g_trial chunk ae 140000 2
run tiltD_policy_trialclut policy clut 140000 2; run tiltD_c10g_trialclut chunk clut 140000 2
n=$(grep -c -E "tiltD_(policy|c10g)_trial(clut)? (policy|chunk) episodes" $L)
[ "$n" = 4 ] || { echo "TRIAL_INCOMPLETE $n" >> $L; exit 1; }
echo TRIAL_DONE >> $L
run tiltD_policy_fresh policy ae 220000 100; run tiltD_c10g_fresh chunk ae 220000 100
run tiltD_policy_freshclut policy clut 220000 100; run tiltD_c10g_freshclut chunk clut 220000 100
echo CHAIN_DONE >> $L
