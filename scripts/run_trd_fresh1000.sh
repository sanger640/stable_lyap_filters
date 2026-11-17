#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; R=results/pnp/vary/state; L=$R/chain2.log
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_FAILV2=1 JF_GRIP=1 JF_GRIP_KEEP=1 JF_SKIP_LOST=1 JF_IBE_EARLY=1 JF_IBE_GRIP=1 JF_IBE_TR=1 JF_TR_PLATEAU=1 JF_TR_CL=1 JF_TR_INNER_D=1 PNP_ARM=chunk
echo "fresh1000 scale-free trust region start $(date)" >> $L
/home/corey/wksp/dp_venv/bin/python eval/pnp_ibe.py run vary_fresh_trd 140000 200 16 >> $R/fresh1000.log 2>&1 && echo "fresh1000 scale-free trust region done $(date)" >> $L || echo "fresh1000 scale-free trust region FAILED $(date)" >> $L
