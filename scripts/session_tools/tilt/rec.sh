#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_VARY=1 RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 TILT_PROFILE=descent
SPECS="C:220019 A:220087 C:220017"; D=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tilt
PNP_ARM=policy python -u $D/rec_tilt.py $D/pol.pkl $SPECS > $D/rec.log 2>&1 || echo REC_POL_FAILED >> $D/rec.log
PNP_ARM=chunk python -u $D/rec_tilt.py $D/c10g.pkl $SPECS >> $D/rec.log 2>&1 || echo REC_C10G_FAILED >> $D/rec.log
echo REC_DONE >> $D/rec.log
