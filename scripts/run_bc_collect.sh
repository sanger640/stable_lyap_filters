#!/bin/bash
# BC demos (user 2026-11-20): scripted expert on A-E + clutter t0-t4, 300 episodes each, seeds 500000+
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/bc; L=results/pnp/vary/state/chain2.log
echo "bc collect start $(date)" >> $L
PNP_NOBJ=8 PNP_LAYOUTS=A,B,C,D,E,t0,t1,t2,t3,t4 PNP_ARM=chunk MUJOCO_GL=egl /home/corey/wksp/dp_venv/bin/python eval/bc_collect.py $R/demos_v1.npz 500000 300 8 >> $R/collect.log 2>&1 && echo "bc collect done $(date)" >> $L || echo "bc collect FAILED $(date)" >> $L
