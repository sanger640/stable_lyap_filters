#!/bin/bash
# Train PyTorch ExtKptFlowWM (KC7b/Step 3 architecture) on the full 1,000-scene x 20-ep (20,000-ep) dataset
# on an Alliance H100 3g.40gb slice (pnp_protocol state_filter_v2.wm_gso.pt_extkpt_20k_ep).
#   sbatch --export=ALL,STEPS=400000,EVERY=100000 cluster/wm_extkpt_1k.sbatch
#SBATCH --account=def-soojeon
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${SLF_ROOT:-/scratch/ali313/slf/repo}"
mkdir -p logs results/program_b/wm_gso/extkpt_pt
module load apptainer

STEPS="${STEPS:-400000}"
EVERY="${EVERY:-100000}"
OUT="${OUT:-results/program_b/wm_gso/extkpt_pt/extkpt_flow_20kep.pt}"
SC_DIR="${SC_DIR:-results/program_b/wm_gso/icwm/scenes}"

CMD="export PYTHONUNBUFFERED=1 CC=/scratch/ali313/slf/ccwrap/cc; python eval/wm_extkpt_pt.py train $OUT $STEPS $EVERY $SC_DIR"
apptainer exec --nv --cleanenv --env "PATH=$PWD/../pyenv/bin:/usr/bin:/bin" -B /project -B /scratch -B $HOME ../torch290.sif bash -c "$CMD"
