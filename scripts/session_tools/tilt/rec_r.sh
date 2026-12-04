#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_VARY=1 RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 TILT_PROFILE=descent
SPECS="A:220078 B:220057 A:220029"; D=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tilt
PNP_ARM=policy python -u $D/rec_tilt.py $D/pol_r.pkl $SPECS > $D/rec_r.log 2>&1 || echo REC_POL_FAILED >> $D/rec_r.log
PNP_ARM=chunk python -u $D/rec_tilt.py $D/c10g_r.pkl $SPECS >> $D/rec_r.log 2>&1 || echo REC_C10G_FAILED >> $D/rec_r.log
echo REC_DONE >> $D/rec_r.log
