cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl
for arm in policy chunk; do PNP_ARM=$arm timeout 1800 python /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/rec_shelf.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/fix_$arm.pkl s02:190000 s10:190000 2>&1 | grep -E "^s[0-9]+:[0-9]+ fail|Error|Trace"; done
