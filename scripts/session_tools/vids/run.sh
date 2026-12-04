#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
VID_ROLL=vary_fresh_C10b.jsonl JF_SUFFIX=_C10b /home/corey/wksp/dp_venv/bin/python eval/pnp_ibe_vids.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids/c10 E:140000 E:140015 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids/c10.log 2>&1
VID_ROLL=vary_fresh_C100b_nosl.jsonl JF_SUFFIX=_C100b /home/corey/wksp/dp_venv/bin/python eval/pnp_ibe_vids.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids/c100 E:140000 E:140015 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids/c100.log 2>&1
echo done >> /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids/c100.log
