#!/bin/bash
# Fig. A truth under one wrong parameter (eval/sep_mismatch.py), CPU node: one worker per theta row.
#   sbatch --job-name=sepmm_<name> --export=ALL,SEPM=<name> cluster/sep_mm.sbatch
#SBATCH --account=def-soojeon
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${SLF_ROOT:-$HOME/projects/def-soojeon/ali313/slf/repo}"
module load apptainer
mkdir -p results/pnp/sep_phase logs
apptainer exec --cleanenv --env "MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,LD_LIBRARY_PATH=$PWD/../glx/osmesa,PATH=$PWD/../pyenv/bin:/usr/bin:/bin" -B /project -B /scratch -B $HOME ../torch290.sif bash -c "source scripts/best_filter_env.sh; export PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C100g CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 SEPM=$SEPM; python eval/sep_mismatch.py truth 40"
