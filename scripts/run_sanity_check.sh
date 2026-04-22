#!/bin/bash
#SBATCH --job-name=3dvlm-sanity
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/sanity_%j.out
#SBATCH --error=logs/sanity_%j.err

set -e

cd /home/mila/c/chandhos/3d_vlm
mkdir -p logs

source activate 3dvlm 2>/dev/null || conda activate 3dvlm

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "================"

# Install vggt if not already installed
pip install --quiet vggt 2>/dev/null || echo "[warn] vggt install failed, sanity check uses mock encoder anyway"

echo ""
echo "Running sanity check..."
python sanity_check.py

echo ""
echo "Done."
