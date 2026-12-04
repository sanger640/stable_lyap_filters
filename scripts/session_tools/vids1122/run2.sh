#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8
JF_SUFFIX=_C100g_u100000 VID_ROLL=vary_fresh_C100g_u100000.jsonl $PY eval/pnp_ibe_vids.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/u100k E:140000 D:140003 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/u100k.log 2>&1
JF_SUFFIX=_C100g VID_ROLL=vary_fresh_C100g.jsonl $PY eval/pnp_ibe_vids.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/u200k E:140000 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/u200k.log 2>&1
echo ALLDONE2 >> /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/run.log
