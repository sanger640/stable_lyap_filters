#!/bin/bash
# 7 more tote + 7 more shelf episodes (CPU only while the WM chain has the GPU), then render once the chain is done
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
TS="t19:190000 t07:190017 t22:190013 t25:190000 t14:190000 t02:190003 t22:190005"
SS="s09:190001 s21:190006 s13:190003 s06:190011 s10:190027 s14:190002 s15:190002"
L=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec10.log; : > $L
PNP_VARY=1 PNP_ARM=policy python -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/rec_tote.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/pol2.pkl $TS > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec10_tp.log 2>&1 &
PNP_VARY=1 PNP_ARM=chunk python -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/rec_tote.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/c10g2.pkl $TS > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec10_tc.log 2>&1 &
PNP_ARM=policy python -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/rec_shelf.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/pol2.pkl $SS > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec10_sp.log 2>&1 &
PNP_ARM=chunk python -u /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/rec_shelf.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/c10g2.pkl $SS > /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec10_sc.log 2>&1 &
wait; echo REC_DONE >> $L
until grep -q "CHAIN_DONE\|FAILED" results/program_b/wm_diag/share_chain.log; do sleep 60; done
unset CUDA_VISIBLE_DEVICES; export MUJOCO_GL=egl
python /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/render_tote.py results/pnp/videos/tote "Tote-to-tote" /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/pol2.pkl /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/tote/c10g2.pkl $TS >> $L 2>&1 || echo RENDER_T_FAILED >> $L
python /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/render_shelf.py results/pnp/videos/shelf "Shelf restocking" /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/pol2.pkl /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/shelf/c10g2.pkl $SS >> $L 2>&1 || echo RENDER_S_FAILED >> $L
echo ALL_DONE >> $L
