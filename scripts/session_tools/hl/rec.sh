cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
set=$1; shift
for arm in policy chunk; do PNP_ARM=$arm python /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec_any.py $set /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/hl/${set}_$arm.pkl "$@" 2>&1 | grep -E "^[A-Za-z0-9]+:[0-9]+ fail|Error|Trace"; done
