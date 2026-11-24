#!/bin/bash
# Adapter in the loop (pnp_protocol state_filter_v2 adapter_loop; user 2026-11-24 "yes set it up after the rorqual batch"). The REAL world is
# off-nominal (friction x0.5 or mass x2); the imagination uses nominal physics, the truth (oracle), the adapter's best candidate (point) or
# copies drawn from the adapter's posterior (posterior); plus the policy alone in that world. Truth nominal: point and posterior vs rq_*_c10g
# (does the adapter cost anything when nothing is wrong?). Rorqual CPU, C10g, seeds 140000-140199, A-E and clutter.
export SLF_ROOT=/scratch/ali313/slf/repo
cd "$SLF_ROOT"
sub() {  # tag extra [time]
  for set in fresh clut; do
    L=""; [ $set = clut ] && L="t0;t1;t2;t3;t4"
    sbatch --parsable --job-name=ad_${set}_$1 --time=${3:-04:00:00} --export=ALL,TAG=ad_${set}_$1,SEED0=140000,NSEED=200,SUFFIX=_C10g,LAYOUTS=$L,EXTRA="$2",SCRIPT=pnp_adapt.py cluster/pnp_rss.sbatch
  done
}
for t in "fric0.5 ADAPT_TRUE_FRIC=0.5 RSS_IMAG_FRIC=0.5" "mass2 ADAPT_TRUE_MASS=2 RSS_IMAG_MASS=2"; do
  set -- $t
  sub $1_policy "$2;PNP_ARM=policy" 01:00:00
  sub $1_nominal "$2"
  sub $1_oracle "$2;$3"
  sub $1_point "$2;ADAPT_MODE=point"
  sub $1_posterior "$2;ADAPT_MODE=posterior"
done
sub nom_point "ADAPT_MODE=point"
sub nom_posterior "ADAPT_MODE=posterior"
