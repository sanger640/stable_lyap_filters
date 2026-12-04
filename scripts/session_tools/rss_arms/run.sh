#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C100g CUDA_VISIBLE_DEVICES= RSS_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PNP_LAYOUTS=E
S=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/rss_arms
for arm in "RSS_IMAG_FRIC=0.5" "RSS_IMAG_MASS=2" "RSS_IMAG_HEIGHT=1.2" "RSS_IMAG_POS=0.01" "RSS_IMAG_DT=4" "RSS_CRITIC_ONLY=1" "RSS_ALWAYS=1" "RSS_FALLBACK=1" "RSS_AGG=split" "RSS_COPIES=4"; do
  tag=rsst_$(echo $arm | tr '=.' '__'); rm -f results/pnp/vary/state/rollouts/$tag.jsonl
  (env $arm timeout 1800 /home/corey/wksp/dp_venv/bin/python eval/pnp_rss.py run $tag 140000 1 1 > $S/$tag.log 2>&1; echo "$tag exit $?" >> $S/done.txt) &
done
wait; echo ALL >> $S/done.txt
