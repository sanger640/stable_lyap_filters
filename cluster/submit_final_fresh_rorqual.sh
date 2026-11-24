#!/bin/bash
# Final fresh-seed confirmation of the headline (pnp_protocol state_filter_v2 final_fresh_seeds; user 2026-11-24 "go with that plan").
# Seeds 180000-180199 (never used), A-E and clutter; scripted policy and BC, each alone and with the C10g filter. Rorqual CPU.
export SLF_ROOT=/scratch/ali313/slf/repo
cd "$SLF_ROOT"
sub() {  # arm extra time [script]
  for set in fresh clut; do
    L=""; [ $set = clut ] && L="t0;t1;t2;t3;t4"
    sbatch --parsable --job-name=ff_${set}_$1 --time=$3 --export=ALL,TAG=ff_${set}_$1,SEED0=180000,NSEED=200,SUFFIX=_C10g,LAYOUTS=$L,EXTRA="$2",SCRIPT=${4:-pnp_rss.py} cluster/pnp_rss.sbatch
  done
}
sub policy "PNP_ARM=policy" 01:00:00
sub c10g "" 05:00:00
sub bcpol "PNP_ARM=policy;PNP_BC=results/pnp/bc/bc_v1.pt" 01:00:00 pnp_bc_rss.py
sub bcc10g "PNP_BC=results/pnp/bc/bc_v1.pt" 05:00:00 pnp_bc_rss.py
