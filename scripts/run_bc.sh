#!/bin/bash
# BC policy (user 2026-11-20): train on the demos, then the fair-test gate: policy alone on 50 gate episodes per layout (seeds 900000+),
# the scripted expert on the same seeds for reference
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/bc; L=results/pnp/vary/state/chain2.log; PY=/home/corey/wksp/dp_venv/bin/python
while kill -0 129375 2>/dev/null; do sleep 60; done
[ -f $R/demos_v1.npz ] || { echo "bc chain: no demos, stop $(date)" >> $L; exit 1; }
source scripts/best_filter_env.sh; export PNP_NOBJ=8 PNP_LAYOUTS=A,B,C,D,E,t0,t1,t2,t3,t4 MUJOCO_GL=egl
$PY eval/pnp_bc.py train $R/demos_v1.npz $R/bc_v1.pt >> $R/train.log 2>&1 && echo "bc train done $(date)" >> $L || { echo "bc train FAILED $(date)" >> $L; exit 1; }
PNP_BC=$R/bc_v1.pt PNP_ARM=policy $PY eval/pnp_bc.py run bc_gate_policy 900000 50 8 >> $R/gate.log 2>&1 || echo "bc gate FAILED $(date)" >> $L
PNP_ARM=policy $PY eval/pnp_ibe.py run expert_gate_policy 900000 50 8 >> $R/gate.log 2>&1 || echo "expert gate FAILED $(date)" >> $L
echo "bc gate done $(date)" >> $L
