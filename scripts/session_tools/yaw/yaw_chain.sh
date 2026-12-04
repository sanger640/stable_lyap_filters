#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters
G=results/program_b/wm_gso/gen450k.log
until grep -q -E "GEN_OK|GEN_FAILED" $G; do sleep 60; done
source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl PNP_VARY=1
L=results/pnp/yaw_stress.log; : > $L
run() { # tag arm layouts seed0 n
  if [ "$3" = clut ]; then export PNP_LAYOUTS=t0,t1,t2,t3,t4; else unset PNP_LAYOUTS; fi
  PNP_ARM=$2 timeout 7200 python -u eval/pnp_yaw.py run $1 $4 $5 12 >> $L 2>&1 || echo "FAILED $1" >> $L
}
run yaw_policy_trial policy ae 140000 2; run yaw_c10g_trial chunk ae 140000 2
run yaw_policy_trialclut policy clut 140000 2; run yaw_c10g_trialclut chunk clut 140000 2
n=$(grep -c -E "yaw_(policy|c10g)_trial(clut)? (policy|chunk) episodes" $L)
[ "$n" = 4 ] || { echo "TRIAL_INCOMPLETE $n" >> $L; exit 1; }
echo TRIAL_DONE >> $L
run yaw_policy_fresh policy ae 210000 100; run yaw_c10g_fresh chunk ae 210000 100
run yaw_policy_freshclut policy clut 210000 100; run yaw_c10g_freshclut chunk clut 210000 100
echo CHAIN_DONE >> $L
