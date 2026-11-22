#!/bin/bash
# Pick-and-place filter evaluation shard (RSS batch, 2026-11-22). Array task i runs seeds SEED0 + i*NPER .. +NPER-1 for every layout
# with PROCS workers, as `python eval/pnp_ibe.py run <TAG>_s<i> <seed> <NPER> <PROCS>` (or SCRIPT=eval/pnp_smooth.py etc.).
#   sbatch --array=0-7 --export=ALL,TAG=cl_fresh_C100g,SEED0=140000,NPER=25,PROCS=8,SUFFIX=_C100g,LAYOUTS=,EXTRA="" cluster/pnp_eval.sbatch
# EXTRA: extra exports for the filter, separated by ';' (e.g. "JF_IMAG_FRIC=0.5;PNP_LAYOUTS=t0,t1,t2,t3,t4").
#SBATCH --account=def-soojeon
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -uo pipefail
cd "${SLF_ROOT:-$HOME/projects/def-soojeon/ali313/slf/repo}"
module load apptainer
i=${SLURM_ARRAY_TASK_ID:-0}; seed=$((SEED0 + i * NPER)); SCRIPT=${SCRIPT:-eval/pnp_ibe.py}
CMD="source scripts/best_filter_env.sh; export PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=$SUFFIX OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1"
[ -n "${LAYOUTS:-}" ] && CMD="$CMD PNP_LAYOUTS=$LAYOUTS"
[ -n "${EXTRA:-}" ] && CMD="$CMD ${EXTRA//;/ }"
CMD="$CMD; python $SCRIPT run ${TAG}_s$i $seed $NPER $PROCS"
mkdir -p results/pnp/vary/state/rollouts logs
apptainer exec --nv --cleanenv --env "MUJOCO_GL=egl,LD_LIBRARY_PATH=/.singularity.d/libs,PATH=$PWD/../pyenv/bin:/usr/bin:/bin" -B /project -B /scratch -B $HOME ../torch290.sif bash -c "$CMD"
