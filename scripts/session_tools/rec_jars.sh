cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
SP="j05:140015 j09:140001 j03:140021 j00:140000 j04:140021 j09:140023"
PNP_ARM=policy PNP_NOBJ=8 JF_SUFFIX=_C10g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= python /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec_jars.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/jars_policy.pkl $SP
PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C10g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= python /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rec_jars.py /tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/jars_C10g.pkl $SP
