#!/bin/bash

mkdir -p slurm_logs feature_cache/whisper-tiny/heads
cd /home/abhishek.agrawal/smart-turn-hinglish

source /etc/profile 2>/dev/null || true
source ~/.bashrc 2>/dev/null || true
module load mamba 2>/dev/null || true
mamba activate smart-turn-hinglish 2>/dev/null || true
export PATH="/home/abhishek.agrawal/micromamba/envs/smart-turn-hinglish/bin:$PATH"

echo "=== Training All Head Architectures on $(hostname) at $(date) ==="
python3 pipeline/train_all_whisper_tiny_heads.py --device cuda
python3 pipeline/train_attention_head.py --encoder whisper-tiny --device cuda
python3 pipeline/train_attention_head.py --encoder whisper-base --device cuda
echo "=== Head Training Complete at $(date) ==="
