#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8 JF_SUFFIX=_C100g
VID_ROLL=vary_fresh_C100g.jsonl $PY eval/pnp_ibe_vids.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/expert E:140015 E:140003 D:140003 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/expert.log 2>&1
PNP_LAYOUTS=t0,t1,t2,t3,t4 VID_ROLL=vary_clut_C100g.jsonl $PY eval/pnp_ibe_vids.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/clut t3:140008 t1:140016 > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/clut.log 2>&1
until grep -q "bc_fresh_C100g.*wall_s" results/pnp/vary/state/c100g_fu.log; do sleep 30; done
PNP_BC=results/pnp/bc/bc_v1.pt VID_ROLL=bc_fresh_C100g.jsonl $PY -c "import sys, runpy; sys.path.insert(0, 'eval'); import pnp_bc; sys.argv = ['pnp_ibe_vids.py', '/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/bc', 'E:140003', 'B:140020']; runpy.run_path('eval/pnp_ibe_vids.py', run_name='__main__')" > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/bc.log 2>&1
echo ALLDONE >> /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/vids1122/run.log
