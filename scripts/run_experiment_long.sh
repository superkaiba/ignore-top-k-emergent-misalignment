#!/bin/bash
#SBATCH --job-name=topk_em
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=4:00:00

# Set cache directories to scratch
export HF_HOME=/network/scratch/t/thomas.jiralerspong/hf_cache
export UV_CACHE_DIR=/network/scratch/t/thomas.jiralerspong/uv_cache
export TRANSFORMERS_CACHE=/network/scratch/t/thomas.jiralerspong/hf_cache/transformers
export HF_DATASETS_CACHE=/network/scratch/t/thomas.jiralerspong/hf_cache/datasets

# Navigate to project directory
cd /home/mila/t/thomas.jiralerspong/ignore_top_k_emergent_misalignment

# Load API keys from .env file if it exists
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Create log directory
mkdir -p slurm_logs

# Print GPU info
nvidia-smi

# Run experiment with provided arguments
echo "Running experiment with args: $@"
uv run python src/run_experiment.py "$@"

# Print final GPU report
echo ""
echo "======== GPU REPORT ========"
nvidia-smi --query-accounted-apps=gpu_utilization,mem_utilization,max_memory_usage,time --format=csv
nvidia-smi
