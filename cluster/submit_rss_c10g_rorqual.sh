#!/bin/bash
# The C10g RSS batch on Rorqual CPU nodes while Nibi is down (planned outage 2026-11-24 08:00 to 11-25 16:00 EST; user 2026-11-24: "id rather
# have results by afternoon"). Same arms, seeds and container as cluster/submit_rss_c10g.sh plus the pos*_nb arms (pos_noise_check), and its
# OWN C10g reference (rq_{fresh,clut}_c10g): every arm is paired with the reference from the same cluster. BC is done locally (not re-run).
export SLF_ROOT=/scratch/ali313/slf/repo
cd "$SLF_ROOT"
sub() {  # arm extra [time]
  for set in fresh clut; do
    L=""; [ $set = clut ] && L="t0;t1;t2;t3;t4"
    sbatch --parsable --job-name=rq_${set}_$1 --time=${3:-04:00:00} --export=ALL,TAG=rq_${set}_$1,SEED0=140000,NSEED=200,SUFFIX=_C10g,LAYOUTS=$L,EXTRA="$2" cluster/pnp_rss.sbatch
  done
}
sub c10g ""
sub c10g_fric0.5 "RSS_IMAG_FRIC=0.5"
sub c10g_fric2 "RSS_IMAG_FRIC=2"
sub c10g_mass0.5 "RSS_IMAG_MASS=0.5"
sub c10g_mass2 "RSS_IMAG_MASS=2"
sub c10g_pos1cm_nb "RSS_IMAG_POS=0.01;RSS_IMAG_POS_NB=1"
sub c10g_pos2cm_nb "RSS_IMAG_POS=0.02;RSS_IMAG_POS_NB=1"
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
