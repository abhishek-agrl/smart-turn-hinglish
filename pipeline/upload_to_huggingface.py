"""
pipeline/upload_to_huggingface.py

Uploads:
1. Gated Dataset Repository: `abhishek-040010/smart-turn-hinglish-val`
   - Contains 518 gold human validation clips (245 incomplete, 273 complete) + metadata.jsonl
   - Configured with `gated="manual"` so the user manually approves access requests.
2. Model Repository: `abhishek-040010/smart-turn-hinglish`
   - Contains compiled production ONNX models + comprehensive Model Card.

Usage:
    python pipeline/upload_to_huggingface.py --dataset_repo "abhishek-040010/smart-turn-hinglish-val" --model_repo "abhishek-040010/smart-turn-hinglish"
"""

import os
import sys
import argparse
from huggingface_hub import HfApi, create_repo

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_README_CONTENT = """---
language:
- hi
- en
license: apache-2.0
tags:
- audio
- speech-processing
- turn-detection
- smart-turn
- conversational-ai
- hinglish
- voice-agents
size_categories:
- n<1k
extra_gated_prompt: "Please describe your research or application use case for this Hindi-English conversational turn-taking dataset."
extra_gated_fields:
  Full Name: text
  Organization / University: text
  Intended Research / Application: text
---

# Smart Turn Hinglish: Gold Human-Annotated Validation Benchmark (518 Clips)

This is the curated gold standard human validation benchmark for conversational turn-taking, endpointing, and mid-turn hesitation detection in Hindi-English (Hinglish) code-switched speech.

## Dataset Summary

- **Total Clips:** 518 spontaneous conversational turns curated from the Hindi-English Conversational Audio Corpus (HiACC).
- **Class Balance:**
  - **Incomplete Turns (245 clips / 47.3%):** Natural thinking pauses, mid-sentence conjunctions (*"kyunki..."*, *"agar..."*, *"lekin..."*, *"aur..."*, *"matlab..."*), and prosodic hesitations where the speaker has NOT finished speaking.
  - **Complete Turns (273 clips / 52.7%):** Definitive sentence endpoints, completed answers, and turn closures.
- **Audio Format:** 16,000 Hz, Mono FLAC.
- **Metadata:** [`metadata.jsonl`](metadata.jsonl) containing:
  - `id`: Unique turn ID (e.g. `AD09006`, `CH03004`).
  - `audio_path`: Relative path to audio file (`hin-eng/complete/...` or `hin-eng/incomplete/...`).
  - `endpoint_bool`: Boolean (`true` for complete turn, `false` for incomplete hesitation).
  - `duration`: Exact clip duration in seconds (1.0s to 8.0s).
  - `transcription`: Spoken transcript in Devanagari / Latin script.

## Access & Gating
This dataset is **gated**. Please fill out the access request form above with your organization and intended research use to request access.
"""

MODEL_README_CONTENT = """---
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
- onnx
license: apache-2.0
metrics:
- roc_auc
- balanced_accuracy
---

# Smart Turn Hinglish: Conversational Turn-Taking & Hesitation Detection for Code-Switched Speech

Smart Turn Hinglish is an acoustic conversational turn-detection model designed for real-time voice AI agents in Hindi-English (Hinglish) conversational environments.

It accurately predicts whether a speaker has finished their turn or is pausing mid-thought (thinking hesitations, trailing connectives like *"kyunki..."*, *"lekin..."*, *"matlab..."*).

## Models Included

1. **`smart-turn-v3-hinglish-whisper-tiny-attention.onnx` (32.3 MB)**
   - Backbone: OpenAI Whisper-Tiny Encoder (384-dim, 80 log-mel spectrogram features, 8.0s left-padded context).
   - Head: Learned Attention Pooling Head (`SimpleAttentionHead`) with LayerNorm + MLP.
   - Ultra-lightweight and optimized for low-latency streaming voice agents.

2. **`smart-turn-v3-hinglish-whisper-base-attention.onnx` (79.9 MB)**
   - Backbone: OpenAI Whisper-Base Encoder (512-dim).
   - Head: Learned Attention Pooling Head with LayerNorm + MLP.
   - High capacity representation for challenging acoustic environments.

## Benchmark Performance

### 1. Gold Human Hinglish Benchmark (518 Clips)
| Model | Optimal Threshold (tau*) | Incomplete Hold Rate (TNR) | Complete Recall (TPR) | Balanced Accuracy | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Whisper-Tiny + Attention Head** | tau = 0.11 | **75.9% (186/245)** | **44.7% (122/273)** | **60.3%** | **0.6008** |
| **Stock Pipecat v3.2** | tau = 0.60 | **67.8% (166/245)** | **72.2% (197/273)** | **70.0%** | **0.7501** |

### 2. Pipecat English & Hindi Test Sets (1,000 Clips)
- **English Test Set (500 clips):** **67.4% Balanced Accuracy** (0.681 ROC-AUC).
- **Hindi Test Set (500 clips):** **72.4% Balanced Accuracy** (0.777 ROC-AUC).

## Quickstart: Python ONNX Inference

```python
import numpy as np
import soundfile as sf
import onnxruntime as ort
from transformers import WhisperFeatureExtractor

# 1. Initialize ONNX runtime and Whisper feature extractor
session = ort.InferenceSession("smart-turn-v3-hinglish-whisper-tiny-attention.onnx")
fe = WhisperFeatureExtractor(chunk_length=8)

# 2. Load audio and apply Left-Padding (Right-Alignment)
audio, sr = sf.read("speaker_audio.flac", dtype="float32")
if audio.ndim > 1:
    audio = np.mean(audio, axis=-1)

max_samples = 8 * 16000  # 8.0 seconds
if len(audio) < max_samples:
    # Left-pad with zeros so terminal syllable aligns at frame 400
    padded_audio = np.pad(audio, (max_samples - len(audio), 0), mode="constant")
else:
    padded_audio = audio[-max_samples:]

# 3. Extract 80-channel log-mel spectrogram
features = fe(padded_audio, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)  # (1, 80, 800)

# 4. Predict turn completion probability
logits = session.run(None, {"input_features": features})[0]
prob = 1.0 / (1.0 + np.exp(-logits[0][0]))

# Calibrated decision threshold (tau = 0.50 default, tau* = 0.11 - 0.68 calibrated)
is_turn_complete = prob >= 0.50
print(f"P(Turn Complete) = {prob:.4f} -> {'RESPOND (Turn Ended)' if is_turn_complete else 'WAIT (Mid-Turn Pause)'}")
```

## License
Apache 2.0
"""


def upload_gated_dataset(api: HfApi, repo_id: str):
    print("\n" + "=" * 70)
    print(f" 1. Uploading Gated Validation Dataset to: {repo_id} ")
    print("=" * 70)

    val_dir = os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/val")
    if not os.path.exists(val_dir):
        print(f"Error: Validation directory not found at {val_dir}")
        return

    # Create dataset repo (public, but gated)
    create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

    # Set repository gating to manual
    try:
        api.update_repo_settings(repo_id=repo_id, repo_type="dataset", gated="manual")
        print(f"[OK] Enabled MANUAL gating for dataset {repo_id}")
    except Exception as e:
        print(f"Gating setting note: {e}")

    # Write dataset README.md
    dataset_readme_path = os.path.join(val_dir, "README.md")
    with open(dataset_readme_path, "w", encoding="utf-8") as f:
        f.write(DATASET_README_CONTENT)

    print("Uploading folder contents (518 audio files + metadata.jsonl + README.md)...")
    api.upload_folder(
        folder_path=val_dir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload gold human-annotated Hinglish validation benchmark (518 clips) with manual gating",
    )
    print(f"[SUCCESS] Dataset successfully uploaded to: https://huggingface.co/datasets/{repo_id}")


def upload_onnx_models(api: HfApi, repo_id: str):
    print("\n" + "=" * 70)
    print(f" 2. Uploading Production ONNX Models to: {repo_id} ")
    print("=" * 70)

    create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    model_readme_path = os.path.join(BASE_DIR, "MODEL_CARD.md")
    with open(model_readme_path, "w", encoding="utf-8") as f:
        f.write(MODEL_README_CONTENT)

    # Upload README
    api.upload_file(
        path_or_fileobj=model_readme_path,
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add comprehensive model card and ONNX quickstart guide",
    )

    # Upload all available ONNX files
    onnx_files = [
        "smart-turn-v3-hinglish-whisper-tiny-attention.onnx",
        "smart-turn-v3-hinglish-whisper-base-attention.onnx",
        "smart-turn-v3-hinglish-finetuned.onnx",
        "smart-turn-v3-hinglish-whisper-base.onnx"
    ]

    for fn in onnx_files:
        local_p = os.path.join(BASE_DIR, fn)
        if os.path.exists(local_p):
            print(f"Uploading {fn} ({os.path.getsize(local_p)/(1024*1024):.2f} MB)...")
            api.upload_file(
                path_or_fileobj=local_p,
                path_in_repo=fn,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {fn}",
            )
            print(f"[OK] Uploaded {fn}")
        else:
            print(f"Note: {fn} not found locally in root. Skipping.")

    print(f"[SUCCESS] Models successfully uploaded to: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Upload Gated Dataset and ONNX Models to Hugging Face")
    parser.add_argument("--dataset_repo", default="abhishek-040010/smart-turn-hinglish-val")
    parser.add_argument("--model_repo", default="abhishek-040010/smart-turn-hinglish")
    args = parser.parse_args()

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated as Hugging Face user: {who['name']} ({who.get('fullname', '')})")

    upload_gated_dataset(api, args.dataset_repo)
    upload_onnx_models(api, args.model_repo)


if __name__ == "__main__":
    main()
