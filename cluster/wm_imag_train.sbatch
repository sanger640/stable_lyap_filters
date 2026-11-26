#!/bin/bash
# World model for the WM-imagination test (eval/wm_imag.py train + gate; pnp_protocol state_filter_v2 wm_imagination) on one H100 slice.
#   sbatch --export=ALL,STEPS=20000 cluster/wm_imag_train.sbatch
#SBATCH --account=def-soojeon
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${SLF_ROOT:-/scratch/ali313/slf/repo}"
module load apptainer
CMD="source scripts/best_filter_env.sh; export PNP_NOBJ=8 JF_SUFFIX=_C10g PYTHONUNBUFFERED=1; python eval/wm_imag.py train results/program_b/wm_play/wm_c10g.pt ${STEPS:-20000} && python eval/wm_imag.py gate results/program_b/wm_play/wm_c10g.pt"
apptainer exec --nv --cleanenv --env "PATH=$PWD/../pyenv/bin:/usr/bin:/bin" -B /project -B /scratch -B $HOME ../torch290.sif bash -c "$CMD"
