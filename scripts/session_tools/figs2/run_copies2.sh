cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl
HELDOUT_RUN=1 timeout 1500 python eval/paper_copies.py h17:140000 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/figs2/copies_h17.log 2>&1
timeout 1500 python eval/paper_copies.py B:140002 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/figs2/copies_B.log 2>&1
grep -h -E "^policy|no edit" /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/figs2/copies_h17.log /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/figs2/copies_B.log
