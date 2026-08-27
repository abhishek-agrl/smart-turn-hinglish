#!/bin/bash

mkdir -p slurm_logs assets
cd /home/abhishek.agrawal/smart-turn-hinglish

source /etc/profile 2>/dev/null || true
source ~/.bashrc 2>/dev/null || true
module load mamba 2>/dev/null || true
mamba activate smart-turn-hinglish 2>/dev/null || true
export PATH="/home/abhishek.agrawal/micromamba/envs/smart-turn-hinglish/bin:$PATH"

echo "=== Running Multi-Dataset Evaluation & Plot Generation on $(hostname) at $(date) ==="
python3 pipeline/evaluate_all_heads_multi_val.py
echo "=== Evaluation Complete at $(date) ==="
