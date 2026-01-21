#!/bin/bash
# Submit all sweep jobs for ignore-top-k experiments
# Usage: bash scripts/run_sweep.sh

cd /home/mila/t/thomas.jiralerspong/ignore_top_k_emergent_misalignment
mkdir -p slurm_logs

# k_percent values: 0, 4, 8, 12, 16
# seeds: 1, 2, 3

for k in 0 4 8 12 16; do
    for seed in 1 2 3; do
        echo "Submitting k=$k, seed=$seed"
        sbatch scripts/run_experiment.sh k_percent=$k seed=$seed
        sleep 1  # Small delay between submissions
    done
done

echo "Submitted 15 jobs (5 k values × 3 seeds)"
