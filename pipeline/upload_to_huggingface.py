"""
pipeline/upload_to_huggingface.py

Uploads fine-tuned Smart Turn Hinglish models and ONNX runtimes to Hugging Face Hub.

Usage:
    python pipeline/upload_to_huggingface.py --repo_id "YOUR_USERNAME/smart-turn-hinglish" --token "HF_TOKEN"
"""

import os
import argparse
from huggingface_hub import HfApi, create_repo

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


MODEL_CARD_TEMPLATE = """---
language:
- hi
- en
tags:
- audio
- speech-processing
- turn-detection
- smart-turn
- conversational-ai
- hinglish
- voice-agents
license: apache-2.0
datasets:
- Abhishekcr448/Hinglish-Everyday-Conversations-1M
- HiACC
metrics:
- roc_auc
- balanced_accuracy
---

# Smart Turn Hinglish: Conversational Turn-Taking & Hesitation Detection for Code-Switched Speech

Smart Turn Hinglish is an acoustic conversational turn-detection model designed for real-time voice AI agents in Hindi-English (Hinglish) environments. It predicts whether a speaker has completed their conversational turn or is momentarily pausing mid-thought (thinking hesitations, trailing connectives like *"kyunki..."*, *"lekin..."*, *"matlab..."*).

## Model Details

- **Architecture Backbone:** OpenAI Whisper-Tiny Encoder (80 log-mel spectrogram features, 8.0s context window)
- **Classification Head:** Multi-layer projection head with concatenated global mean and terminal-second pooling
- **Input Audio:** 16,000 Hz, mono PCM / FLAC / WAV
- **Input Feature Shape:** `(batch_size, 80, 800)`
- **Output:** Logit probability $P(\\text{Turn Complete} \\mid \\text{Audio})$
- **Runtime Formats:** PyTorch (`.pt`) and Optimized ONNX (`smart-turn-v3-hinglish-finetuned.onnx`, 32 MB)

## Benchmark on 518-Clip Gold Human Hinglish Dataset

| Model | Turn Hold Rate (Incomplete Turns) | Balanced Accuracy | Validation ROC-AUC |
| :--- | :--- | :--- | :--- |
| **Smart Turn Hinglish (Fine-Tuned)** | **78.8% (193 / 245)** | **58.8%** | **0.612** |
| **Whisper-Base + Conv1D Head** | **76.3% (187 / 245)** | **68.7%** | **0.691** |
| Stock Pipecat Smart Turn v3.2 | 0.0% (0 / 245) | 50.0% | 0.695 |

## Quickstart with ONNX Runtime

```python
import numpy as np
import soundfile as sf
import onnxruntime as ort
from transformers import WhisperFeatureExtractor

# 1. Load feature extractor & ONNX session
fe = WhisperFeatureExtractor(chunk_length=8)
session = ort.InferenceSession("smart-turn-v3-hinglish-finetuned.onnx")

# 2. Load and extract log-mel spectrogram from last 8 seconds
audio, sr = sf.read("user_audio.flac", dtype="float32")
if len(audio) > 8 * 16000:
    audio = audio[-8 * 16000:]

features = fe(audio, sampling_rate=16000, return_tensors="np").input_features  # (1, 80, 800)

# 3. Predict turn completion probability
logits = session.run(None, {"input_features": features.astype(np.float32)})[0]
prob = 1.0 / (1.0 + np.exp(-logits[0][0]))

# Calibrated Hinglish decision threshold: 0.30 - 0.52
is_complete = prob >= 0.30
print(f"Turn Complete Probability: {prob:.3f} -> {'RESPOND' if is_complete else 'WAIT / HOLD'}")
```

## Citation & License

- **License:** Apache 2.0
"""


def main():
    parser = argparse.ArgumentParser(description="Upload Smart Turn Hinglish to Hugging Face Hub")
    parser.add_argument("--repo_id", required=True, help="Target HF repository, e.g. username/smart-turn-hinglish")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN"), help="Hugging Face API token")
    parser.add_argument("--onnx_path", default="smart-turn-v3-hinglish-finetuned.onnx")
    parser.add_argument("--ckpt_path", default="checkpoints/smart_turn_v3_hinglish_finetuned.pt")
    args = parser.parse_args()

    if not args.token:
        print("Error: Hugging Face token must be provided via --token or HF_TOKEN environment variable.")
        return

    api = HfApi(token=args.token)

    print(f"Creating / verifying repository: {args.repo_id}...")
    create_repo(repo_id=args.repo_id, token=args.token, repo_type="model", exist_ok=True)

    # 1. Upload Model Card
    readme_path = os.path.join(BASE_DIR, "HF_README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(MODEL_CARD_TEMPLATE)

    print(f"Uploading README.md...")
    api.upload_file(
        path_or_fileobj=readme_path,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    if os.path.exists(readme_path):
        os.remove(readme_path)

    # 2. Upload ONNX Model
    onnx_file = os.path.join(BASE_DIR, args.onnx_path)
    if os.path.exists(onnx_file):
        print(f"Uploading ONNX model: {onnx_file}...")
        api.upload_file(
            path_or_fileobj=onnx_file,
            path_in_repo=os.path.basename(onnx_file),
            repo_id=args.repo_id,
            repo_type="model",
        )

    # 3. Upload PyTorch Checkpoint
    ckpt_file = os.path.join(BASE_DIR, args.ckpt_path)
    if os.path.exists(ckpt_file):
        print(f"Uploading PyTorch checkpoint: {ckpt_file}...")
        api.upload_file(
            path_or_fileobj=ckpt_file,
            path_in_repo=os.path.basename(ckpt_file),
            repo_id=args.repo_id,
            repo_type="model",
        )

    print(f"\nUpload complete! Model available at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
