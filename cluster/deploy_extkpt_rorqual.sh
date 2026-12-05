#!/bin/bash
# One-command sync + SLURM launch for ExtKptFlowWM 20k-ep 400k-step training on Rorqual H100.
# Uses SSH ControlMaster so you only approve Alliance Duo MFA once!
# Usage: bash cluster/deploy_extkpt_rorqual.sh [STEPS=400000]
set -euo pipefail
STEPS="${1:-400000}"
HOST="${CLUSTER_HOST:-ali313@rorqual.alliancecan.ca}"
REMOTE="${SLF_ROOT:-/scratch/ali313/slf/repo}"
SOCK="/tmp/slf_rorqual_mux_$$"

cleanup() { ssh -S "$SOCK" -O exit "$HOST" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== [1/3] Opening SSH session to $HOST (approve Duo MFA once) ==="
ssh -M -S "$SOCK" -fN "$HOST"

echo "=== [2/3] Syncing eval/wm_extkpt_pt.py, cluster/wm_extkpt_1k.sbatch, and ext_kpts/ (~3 MB) ==="
ssh -S "$SOCK" "$HOST" "mkdir -p $REMOTE/eval $REMOTE/cluster $REMOTE/results/program_b/wm_gso/ext_kpts $REMOTE/logs"
rsync -az -e "ssh -S $SOCK" eval/wm_extkpt_pt.py "$HOST:$REMOTE/eval/"
rsync -az -e "ssh -S $SOCK" cluster/wm_extkpt_1k.sbatch "$HOST:$REMOTE/cluster/"
rsync -az -e "ssh -S $SOCK" results/program_b/wm_gso/ext_kpts/ "$HOST:$REMOTE/results/program_b/wm_gso/ext_kpts/"

echo "=== [3/3] Checking 20k-ep icwm/scenes dataset & submitting SLURM job (STEPS=$STEPS) ==="
ssh -S "$SOCK" "$HOST" "cd $REMOTE && ls results/program_b/wm_gso/icwm/scenes/*.npz | wc -l && sbatch --export=ALL,STEPS=$STEPS,EVERY=100000 cluster/wm_extkpt_1k.sbatch && squeue -u ali313"
