#!/bin/bash

mkdir -p slurm_logs feature_cache
cd /home/abhishek.agrawal/smart-turn-hinglish

source /etc/profile 2>/dev/null || true
source ~/.bashrc 2>/dev/null || true
module load mamba 2>/dev/null || true
mamba activate smart-turn-hinglish 2>/dev/null || true
export PATH="/home/abhishek.agrawal/micromamba/envs/smart-turn-hinglish/bin:$PATH"

echo "=== Caching 10k Left-Padded Representations on $(hostname) at $(date) ==="
python3 pipeline/cache_features.py --encoder openai/whisper-tiny --max_train_samples 10000 --batch_size 64
python3 pipeline/cache_features.py --encoder openai/whisper-base --max_train_samples 10000 --batch_size 64
echo "=== Feature Caching Complete at $(date) ==="
