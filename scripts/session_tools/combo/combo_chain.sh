#!/bin/bash
# combined turn + tilt on the clock (pnp_protocol state_filter_v2.combo_clock_stress); one eval pool at a time
cd /home/corey/wksp/stable_lyap_filters
source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl PNP_VARY=1
L=results/pnp/combo_stress.log; : > $L
run() { # script tag arm layouts seed0 n
  while pgrep -f "[w]mi2_replay.py|[w]mi_plaus.py|[w]mi_collect.py" >/dev/null; do sleep 60; done
  if [ "$4" = clut ]; then export PNP_LAYOUTS=t0,t1,t2,t3,t4; else unset PNP_LAYOUTS; fi
  PNP_ARM=$3 timeout 7200 python -u eval/$1 run $2 $5 $6 12 >> $L 2>&1 || echo "FAILED $2" >> $L
}
run pnp_combo.py combo_policy_trial policy ae 140000 2; run pnp_combo.py combo_c10g_trial chunk ae 140000 2
run pnp_combo.py combo_policy_trialclut policy clut 140000 2; run pnp_combo.py combo_c10g_trialclut chunk clut 140000 2
n=$(grep -c -E "combo_(policy|c10g)_trial(clut)? (policy|chunk) episodes" $L)
[ "$n" = 4 ] || { echo "TRIAL_INCOMPLETE $n" >> $L; exit 1; }
echo TRIAL_DONE >> $L
export TILT_PROFILE=descent
run pnp_tilt.py tiltD_policy_s230 policy ae 230000 100; run pnp_tilt.py tiltD_policy_s230clut policy clut 230000 100
unset TILT_PROFILE
run pnp_combo.py combo_policy_fresh policy ae 230000 100; run pnp_combo.py combo_c10g_fresh chunk ae 230000 100
run pnp_combo.py combo_policy_freshclut policy clut 230000 100; run pnp_combo.py combo_c10g_freshclut chunk clut 230000 100
echo CHAIN_DONE >> $L
