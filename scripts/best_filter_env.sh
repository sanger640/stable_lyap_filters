# Current default filter (user 2026-11-17): source this before eval/pnp_ibe.py
# simulator-trained critic (scoring failure label, gripper in the action, keep by default) + imagine before editing + discrete gripper choice
# + trust region judged with the filter acting inside imagination, inner nudges at the trust region's own radius (no hand-set scale)
# + 2a: each trust-region try also tests Adam's path at the same radius; imagination keeps the one with fewer copies wrong (user 2026-11-17)
# 1000 fresh episodes (seeds 140000+): 32 failures / 988 successes (straight-only trust region 70 / 986, policy 268 / 980)
export PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_FAILV2=1 JF_GRIP=1 JF_GRIP_KEEP=1
export JF_IBE_EARLY=1 JF_IBE_GRIP=1 JF_IBE_TR=1 JF_TR_PLATEAU=1 JF_TR_CL=1 JF_TR_INNER_D=1 JF_TR_2DIR=1
export JF_FAST=1                                        # exact speedups (user 2026-11-17): bit-identical results, about 2.6x less compute per episode
# skip-when-lost removed (user 2026-11-20): a lost verdict (V < 0) no longer returns the move unedited; it is checked, imagined and edited like any other (sweep critics: clutter 224 / 195 -> 124 / 110)
