#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C100g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUNBUFFERED=1
V=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vid
C="PNP_LAYOUTS=t0,t1,t2,t3,t4"
r() { env $1 python eval/pnp_replay_vid.py rec $2 $V/$3.pkl ${@:4} > $V/$3.log 2>&1 & }
r "$C RSS_IMAG_MASS=2" pnp_rss clut_mass2 t0:140061 t0:140013
r "$C RSS_IMAG_MASS=2 RSS_MARGIN=3" pnp_margin clut_margin3_mass2 t0:140061 t0:140013
r "$C RSS_IMAG_FRIC=0.5" pnp_rss clut_fric0.5 t0:140181 t0:140025
r "$C RSS_IMAG_FRIC=0.5 RSS_RAND=1" pnp_randphys clut_rand_fric0.5 t0:140181 t0:140025
r "X=1" pnp_rss fresh_ref A:140048 B:140100
r "RSS_RAND=1" pnp_randphys fresh_rand A:140048 B:140100
wait; echo ALLDONE
