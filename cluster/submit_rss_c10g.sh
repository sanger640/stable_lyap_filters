#!/bin/bash
# RSS batch re-run with the headline critic _C10g (user 2026-11-23: "use c10g as headline filter ... run unseen learned policy with c10g and
# imperfect imagination, baselines, compute"). Same arms and seeds as cluster/submit_rss.sh; the reference is rss_{fresh,clut}_c10g. Not re-run:
# fallback (no critic: identical), pos1cm / pos2cm (replaced by the neighbours-only check, pnp_protocol pos_noise_check). Plus the BC policy
# alone and with _C10g through eval/pnp_bc_rss.py. Run on Nibi from the repo root.
cd "${SLF_ROOT:-$HOME/projects/def-soojeon/ali313/slf/repo}"
sub() {  # tag extra [time] [script]
  for set in fresh clut; do
    L=""; [ $set = clut ] && L="t0;t1;t2;t3;t4"
    sbatch --parsable --job-name=${set}_$1 --time=${3:-04:00:00} --export=ALL,TAG=${4:-rss}_${set}_$1,SEED0=140000,NSEED=200,SUFFIX=_C10g,LAYOUTS=$L,EXTRA="$2",SCRIPT=${5:-pnp_rss.py} cluster/pnp_rss.sbatch
  done
}
sub c10g_fric0.5 "RSS_IMAG_FRIC=0.5"
sub c10g_fric2 "RSS_IMAG_FRIC=2"
sub c10g_mass0.5 "RSS_IMAG_MASS=0.5"
sub c10g_mass2 "RSS_IMAG_MASS=2"
sub c10g_height0.8 "RSS_IMAG_HEIGHT=0.8"
sub c10g_height1.2 "RSS_IMAG_HEIGHT=1.2"
sub c10g_dt4 "RSS_IMAG_DT=4"
sub c10g_criticonly "RSS_CRITIC_ONLY=1"
sub c10g_always "RSS_ALWAYS=1"
sub c10g_aggmaj "RSS_AGG=majority"
sub c10g_aggsplit "RSS_AGG=split"
sub c10g_copies2 "RSS_COPIES=2"
sub c10g_copies4 "RSS_COPIES=4"
sub c10g_copies16 "RSS_COPIES=16" 10:00:00
sub policy "PNP_BC=results/pnp/bc/bc_v1.pt;PNP_ARM=policy" 01:00:00 bc pnp_bc_rss.py
sub C10g "PNP_BC=results/pnp/bc/bc_v1.pt" 04:00:00 bc pnp_bc_rss.py
