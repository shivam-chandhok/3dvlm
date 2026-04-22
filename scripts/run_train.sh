#!/bin/bash
#SBATCH --job-name=3dvlm-train
#SBATCH --partition=main
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -e

cd /home/mila/c/chandhos/3d_vlm
mkdir -p logs checkpoints

source activate 3dvlm 2>/dev/null || conda activate 3dvlm
module load cuda/12.6.0
echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================"

# Ensure vggt is installed
pip install --quiet vggt

# Run with accelerate across all allocated GPUs
accelerate launch --num_processes 4 --mixed_precision bf16 train.py --config configs/train_config.yaml --resume /home/mila/c/chandhos/scratch/scannet/checkpoints/epoch_4

echo ""
echo "Training complete."
