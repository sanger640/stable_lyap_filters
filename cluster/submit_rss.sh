#!/bin/bash
# RSS batch (pnp_protocol state_filter_v2.rss_batch): every arm on A-E and on clutter, fresh seeds 140000-140199; plus the headline check
# (_C100g 200k vs 100k updates) on unused seeds 170000-170199. Run on Nibi from the repo root.
cd "${SLF_ROOT:-$HOME/projects/def-soojeon/ali313/slf/repo}"
sub() {  # tag extra suffix seed0 [cpus]
  for set in fresh clut; do
    L=""; [ $set = clut ] && L="t0;t1;t2;t3;t4"
    sbatch --job-name=rss_${set}_$1 --cpus-per-task=${5:-48} --export=ALL,TAG=rss_${set}_$1,SEED0=$4,NSEED=200,SUFFIX=$3,LAYOUTS=$L,EXTRA="$2" cluster/pnp_rss.sbatch
  done
}
sub ref "" _C100g 140000
sub fric0.5 "RSS_IMAG_FRIC=0.5" _C100g 140000
sub fric2 "RSS_IMAG_FRIC=2" _C100g 140000
sub mass0.5 "RSS_IMAG_MASS=0.5" _C100g 140000
sub mass2 "RSS_IMAG_MASS=2" _C100g 140000
sub height0.8 "RSS_IMAG_HEIGHT=0.8" _C100g 140000
sub height1.2 "RSS_IMAG_HEIGHT=1.2" _C100g 140000
sub pos1cm "RSS_IMAG_POS=0.01" _C100g 140000
sub pos2cm "RSS_IMAG_POS=0.02" _C100g 140000
sub dt4 "RSS_IMAG_DT=4" _C100g 140000
sub criticonly "RSS_CRITIC_ONLY=1" _C100g 140000
sub always "RSS_ALWAYS=1" _C100g 140000
sub fallback "RSS_FALLBACK=1" _C100g 140000
sub aggmaj "RSS_AGG=majority" _C100g 140000
sub aggsplit "RSS_AGG=split" _C100g 140000
sub copies2 "RSS_COPIES=2" _C100g 140000
sub copies4 "RSS_COPIES=4" _C100g 140000
sub copies16 "RSS_COPIES=16" _C100g 140000
sub hl200k "" _C100g 170000
sub hl100k "" _C100g_u100000 170000
