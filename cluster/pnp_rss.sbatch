#!/bin/bash
# RSS evaluation arms on CPU nodes (2026-11-22; eval/pnp_rss.py, critic on the CPU). One job = one arm = all layouts x NSEED seeds.
#   sbatch --job-name=<tag> --export=ALL,TAG=<tag>,SEED0=140000,NSEED=200,SUFFIX=_C100g,LAYOUTS=,EXTRA="RSS_IMAG_FRIC=0.5" cluster/pnp_rss.sbatch
# EXTRA: extra exports separated by ";". LAYOUTS empty = A-E; "t0;t1;t2;t3;t4" = clutter (sbatch --export splits on commas).
#SBATCH --account=def-soojeon
#SBATCH --cpus-per-task=48
#SBATCH --mem=250G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${SLF_ROOT:-$HOME/projects/def-soojeon/ali313/slf/repo}"
module load apptainer
CMD="source scripts/best_filter_env.sh; export PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=$SUFFIX RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1"
[ -n "${LAYOUTS:-}" ] && CMD="$CMD PNP_LAYOUTS=${LAYOUTS//;/,}"
[ -n "${EXTRA:-}" ] && CMD="$CMD ${EXTRA//;/ }"
CMD="$CMD; python eval/${SCRIPT:-pnp_rss.py} run $TAG $SEED0 $NSEED ${PROCS:-$SLURM_CPUS_PER_TASK}"
mkdir -p results/pnp/vary/state/rollouts logs
apptainer exec --cleanenv --env "MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,LD_LIBRARY_PATH=$PWD/../glx/osmesa,PATH=$PWD/../pyenv/bin:/usr/bin:/bin" -B /project -B /scratch -B $HOME ../torch290.sif bash -c "$CMD"
