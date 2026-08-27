#!/bin/bash

mkdir -p slurm_logs assets
cd /home/abhishek.agrawal/smart-turn-hinglish

source /etc/profile 2>/dev/null || true
source ~/.bashrc 2>/dev/null || true
module load mamba 2>/dev/null || true
mamba activate smart-turn-hinglish 2>/dev/null || true
export PATH="/home/abhishek.agrawal/micromamba/envs/smart-turn-hinglish/bin:$PATH"

echo "=== Running Optuna Head Architecture Search on $(hostname) at $(date) ==="
python3 pipeline/optuna_search.py --encoder whisper-tiny --trials 50 --device cuda
python3 pipeline/optuna_search.py --encoder whisper-base --trials 50 --device cuda
echo "=== Optuna Search Complete at $(date) ==="
