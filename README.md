# Smart Turn Hinglish: Conversational Turn-Taking and Hesitation Detection for Code-Switched Speech

An acoustic conversational turn-detection and endpointing model for real-time voice AI agents in Hindi-English (Hinglish) conversational environments.

Smart Turn Hinglish determines whether a speaker has completed their conversational turn or is pausing mid-thought (thinking hesitations, mid-sentence connectives like *"kyunki..."*, *"lekin..."*, *"matlab..."*).

## Hugging Face Hub Repositories

| Repository | Link | Type | Description |
| :--- | :--- | :--- | :--- |
| **Gated Validation Benchmark** | [`abhishek-040010/smart-turn-hinglish-val`](https://huggingface.co/datasets/abhishek-040010/smart-turn-hinglish-val) | **Dataset (Gated / Manual Approval)** | 518 gold human Hinglish turns (245 incomplete, 273 complete) with metadata and audio. |
| **Compiled Production Models** | [`abhishek-040010/smart-turn-hinglish`](https://huggingface.co/abhishek-040010/smart-turn-hinglish) | **Model Hub (Public)** | Production ONNX runtimes for Whisper-Tiny & Whisper-Base with Learned Attention heads. |

---

## Comprehensive Benchmark Across Hinglish, English, and Hindi Validation Sets

### 1. Custom Human Hinglish Validation Benchmark (518 Clips)
*245 Incomplete Turns (mid-turn thinking pauses, trailing connectives), 273 Complete Turns*

| Model Architecture | Training Strategy | Optimal Threshold ($\tau^*$) | Incomplete Hold Rate (TNR) | Complete Recall (TPR) | Balanced Accuracy | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stock Pipecat Smart Turn v3.2** | Pretrained English Weights | $\tau = 0.60$ | **67.8% (166 / 245 held)** | **72.2% (197 / 273)** | **70.0%** | **0.7501** |
| **Whisper-Tiny + Conv1D Head** | 10k Synthetic + Frozen Backbone | $\tau = 0.16$ | **45.3% (111 / 245 held)** | **76.9% (210 / 273)** | **61.1%** | **0.6279** |
| **Whisper-Tiny + Attention Head** | 10k Synthetic + Frozen Backbone | $\tau = 0.11$ | **75.9% (186 / 245 held)** | **44.7% (122 / 273)** | **60.3%** | **0.6008** |
| **Fine-Tuned Pipecat Head** | 10k Synthetic Fine-Tuning | $\tau = 0.07$ | **51.8% (127 / 245 held)** | **67.4% (184 / 273)** | **59.6%** | **0.5837** |
| **Whisper-Tiny + BiLSTM Head** | 10k Synthetic + Frozen Backbone | $\tau = 0.06$ | **72.7% (178 / 245 held)** | **44.3% (121 / 273)** | **58.5%** | **0.6399** |
| **Whisper-Tiny + Linear (Pipecat MLP)** | 10k Synthetic + Frozen Backbone | $\tau = 0.06$ | **63.7% (156 / 245 held)** | **53.1% (145 / 273)** | **58.4%** | **0.5962** |

---

### 2. Official Pipecat English Validation Set (500 Clips)
*250 Incomplete Turns, 250 Complete Turns from `pipecat-ai/smart-turn-data-v3.2-test`*

| Model Architecture | Optimal Threshold ($\tau^*$) | Incomplete Hold Rate (TNR) | Complete Recall (TPR) | Balanced Accuracy | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stock Pipecat Smart Turn v3.2** | $\tau = 0.82$ | **96.4% (241 / 250 held)** | **94.8% (237 / 250)** | **95.6%** | **0.9867** |
| **Whisper-Tiny + Attention Head** | $\tau = 0.57$ | **71.2% (178 / 250 held)** | **63.6% (159 / 250)** | **67.4%** | **0.6812** |
| **Fine-Tuned Pipecat Head** | $\tau = 0.72$ | **62.4% (156 / 250 held)** | **68.8% (172 / 250)** | **65.6%** | **0.6260** |
| **Whisper-Tiny + Conv1D Head** | $\tau = 0.93$ | **69.2% (173 / 250 held)** | **58.8% (147 / 250)** | **64.0%** | **0.6653** |
| **Whisper-Tiny + BiLSTM Head** | $\tau = 0.20$ | **66.4% (166 / 250 held)** | **60.0% (150 / 250)** | **63.2%** | **0.6484** |
| **Whisper-Tiny + Linear (Pipecat MLP)** | $\tau = 0.70$ | **57.6% (144 / 250 held)** | **67.2% (168 / 250)** | **62.4%** | **0.6051** |

---

### 3. Official Pipecat Hindi Validation Set (500 Clips)
*250 Incomplete Turns, 250 Complete Turns from `pipecat-ai/smart-turn-data-v3.2-test`*

| Model Architecture | Optimal Threshold ($\tau^*$) | Incomplete Hold Rate (TNR) | Complete Recall (TPR) | Balanced Accuracy | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stock Pipecat Smart Turn v3.2** | $\tau = 0.92$ | **91.2% (228 / 250 held)** | **91.2% (228 / 250)** | **91.2%** | **0.9749** |
| **Whisper-Tiny + BiLSTM Head** | $\tau = 0.11$ | **76.4% (191 / 250 held)** | **84.0% (210 / 250)** | **80.2%** | **0.8803** |
| **Whisper-Tiny + Conv1D Head** | $\tau = 0.70$ | **72.0% (180 / 250 held)** | **77.2% (193 / 250)** | **74.6%** | **0.7803** |
| **Whisper-Tiny + Attention Head** | $\tau = 0.68$ | **72.4% (181 / 250 held)** | **72.4% (181 / 250)** | **72.4%** | **0.7771** |
| **Fine-Tuned Pipecat Head** | $\tau = 0.75$ | **68.0% (170 / 250 held)** | **69.6% (174 / 250)** | **68.8%** | **0.7437** |
| **Whisper-Tiny + Linear (Pipecat MLP)** | $\tau = 0.41$ | **59.6% (149 / 250 held)** | **75.6% (189 / 250)** | **67.6%** | **0.7279** |

---

## Visualizations

### Empirical ROC Curves Across Validation Sets (Hinglish, English, Hindi)
![Multi-Dataset ROC Curves](assets/roc_curves_multi_dataset.png)

### Balanced Accuracy Across Models and Datasets
![Balanced Accuracy Comparison](assets/balanced_accuracy_comparison.png)

### Confusion Matrices: Custom Hinglish Benchmark
![Confusion Matrices Hinglish](assets/confusion_matrices_hinglish.png)

### Confusion Matrices: Official Pipecat English Benchmark
![Confusion Matrices English](assets/confusion_matrices_pipecat_english.png)

### Confusion Matrices: Official Pipecat Hindi Benchmark
![Confusion Matrices Hindi](assets/confusion_matrices_pipecat_hindi.png)

---

## Research and Development Timeline

### 1. Understanding Pipecat Smart Turn and Left-Padded Temporal Alignment
Pipecat's Smart Turn architecture consumes up to 8.0 seconds of 16 kHz audio, extracts an 80-channel log-mel spectrogram, processes it through a Whisper encoder, and predicts the probability $P(\text{Turn Complete} \mid \text{Audio})$.

Key architectural insight:
- **Left-Padding / Right-Alignment:** Because streaming voice agents evaluate turn completion in real time at the pause boundary, audio shorter than 8.0s must be padded on the **left** with silence zeros. This ensures that the speaker's final spoken syllable and trailing breath always align at the terminal frame (frame 400), preventing feature dilution.

### 2. Dataset Discovery and the Hinglish Data Void
A search for publicly available conversational turn-taking datasets in Hindi-English revealed no standardized benchmarks. Addressing this required constructing both a custom human-annotated validation benchmark and a synthetic training corpus.

### 3. Custom Human-Annotated Validation Benchmark (HiACC)
To establish a reliable ground truth, 518 natural conversational turns were curated from the Hinglish Adult & Children code-switched Corpus (HiACC):
- **Annotation Tooling:** Built a local web-based audio annotation tool (`annotate_ui.py`) supporting waveform visual inspection, instantaneous audio playback, and metadata tagging.
- **Dataset Composition:** 273 complete conversational turns and 245 incomplete turns (trailing conjunctions, thinking pauses, natural hesitations).
- **Natural Filename Preservation:** Preserved natural speaker and session IDs (e.g. `AD09006.flac`, `CH03004.flac`) across raw and annotated splits.

### 4. Synthetic Training Corpus Generation
To generate training data at scale following the Smart Turn methodology:
1. **Source Corpus:** Extracted raw conversational turns from `Abhishekcr448/Hinglish-Everyday-Conversations-1M`.
2. **Text Processing Pipeline:** Built `dataset_prep/prep_hinglish_manifest.py` to create:
   - Complete turns with clean punctuation and mid-turn thinking fillers (*", matlab, "*, *", um, "*).
   - Incomplete turns via conjunction slicing (*"agar"*, *"lekin"*, *"kyunki"*, *"aur"* with trailing ellipsis), trailing fillers (*"actually..."*, *"basically..."*), and word boundary cuts.
3. **TTS Engine Evaluation:** Evaluated open-source and free TTS engines (including IndicF5 and Edge-TTS) via human listening tests. Selected Microsoft Edge-TTS (`hi-IN-MadhurNeural` and `hi-IN-SwaraNeural`) for its natural code-switched pronunciation, phoneme clarity, and prosody.
4. **Audio Synthesis:** Built `dataset_prep/synthesize_edgetts.py` for parallel async synthesis to 16 kHz mono FLAC files, producing a 10,000-sample balanced dataset.

### 5. Frozen Encoder Feature Caching and Optuna Architecture Search
To evaluate representation backbones without catastrophic forgetting or synthetic TTS overfitting:
- **Encoders Evaluated:** `openai/whisper-tiny` (384-dim, ~8M params) and `openai/whisper-base` (512-dim, ~20M params), keeping encoder backbones strictly frozen.
- **Classification Heads Evaluated:** `Conv1DHead` (1D temporal convolutions), `SimpleAttentionHead` (learned temporal attention pooling), `MLPHead` (mean/max/last-k pooling), and `BiLSTMHead`.
- **Search Optimization:** Conducted 50-trial Optuna studies on GPU compute nodes tracking Validation ROC-AUC.
- **Key Finding:** 1D temporal convolutions (`Conv1DHead`, $k=5$) on Whisper-Base achieved **0.7032 ROC-AUC** on the 10k dataset, while learned attention and BiLSTM achieved strong boundary tracking on Whisper-Tiny (**0.6700 ROC-AUC**). Reported only the Whisper-Tiny numbers in the graphs above.

---

## Pipeline Execution Guide

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/smart-turn-hinglish.git
cd smart-turn-hinglish

# Create and activate conda environment
conda create -n smart-turn-hinglish python=3.10 -y
conda activate smart-turn-hinglish

# Install dependencies
pip install -r requirements.txt
```

### 2. Synthetic Dataset Generation

```bash
# Generate balanced 10k text manifest
python dataset_prep/prep_hinglish_manifest.py --num_samples 10000 --output_file dataset_prep/hinglish_manifest.jsonl

# Synthesize audio to 16 kHz mono FLAC via Edge-TTS
python dataset_prep/synthesize_edgetts.py --manifest dataset_prep/hinglish_manifest.jsonl --out_dir dataset_smart_turn_hinglish/train --concurrency 16
```

### 3. Human Annotation Tool (Optional: Create your own custom validation set)

```bash
# Launch interactive web annotation tool for custom validation audio
python annotate_ui.py

# Open in browser: http://localhost:8000
```

### 4. Feature Extraction and Representation Caching

```bash
# Pre-extract features for all candidate encoders
python pipeline/cache_features.py --encoder whisper-tiny --device cuda
python pipeline/cache_features.py --encoder whisper-base --device cuda
python pipeline/cache_mms_features.py --device cuda
```

### 5. Optuna Hyperparameter and Architecture Search

```bash
# Run 50-trial architecture search on Whisper-Base
python pipeline/optuna_search.py --encoder whisper-base --n_trials 50 --device cuda

# Run 50-trial architecture search on Whisper-Tiny
python pipeline/optuna_search.py --encoder whisper-tiny --n_trials 50 --device cuda
```

### 6. End-to-End Fine-Tuning and ONNX Export

```bash
# Fine-tune Whisper-Tiny encoder and classification head end-to-end
python pipeline/finetune_smart_turn.py --epochs 10 --batch_size 64 --encoder_lr 2e-5 --head_lr 5e-4 --device cuda

# Output model: smart-turn-v3-hinglish-finetuned.onnx (32.27 MB)
```

### 7. Evaluation Benchmark

```bash
# Evaluate baseline and fine-tuned ONNX models on custom validation set
python evaluate_smart_turn.py
```

---

## ONNX Inference Quickstart from Hugging Face Hub

```python
import numpy as np
import soundfile as sf
import onnxruntime as ort
from transformers import WhisperFeatureExtractor
from huggingface_hub import hf_hub_download

# 1. Download production ONNX model from Hugging Face Hub
model_path = hf_hub_download(
    repo_id="abhishek-040010/smart-turn-hinglish",
    filename="smart-turn-v3-hinglish-whisper-tiny-attention.onnx"
)
session = ort.InferenceSession(model_path)
fe = WhisperFeatureExtractor(chunk_length=8)

# 2. Load audio and apply Left-Padding (Right-Alignment)
audio, sr = sf.read("speaker_audio.flac", dtype="float32")
if audio.ndim > 1:
    audio = np.mean(audio, axis=-1)

max_samples = 8 * 16000  # 8.0 seconds
if len(audio) < max_samples:
    # Left-pad with zeros so final spoken syllable aligns at frame 400
    padded_audio = np.pad(audio, (max_samples - len(audio), 0), mode="constant")
else:
    padded_audio = audio[-max_samples:]

# 3. Extract 80-channel log-mel spectrogram
features = fe(padded_audio, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)  # (1, 80, 800)

# 4. Predict turn completion probability
logits = session.run(None, {"input_features": features})[0]
prob = 1.0 / (1.0 + np.exp(-logits[0][0]))

# Calibrated decision threshold (tau = 0.50 default, tau* = 0.11 calibrated for high hold rate)
is_turn_complete = prob >= 0.50
print(f"P(Turn Complete) = {prob:.4f} -> {'RESPOND (Turn Completed)' if is_turn_complete else 'WAIT / HOLD (Mid-Turn Pause)'}")
```

---

## Gated Dataset Access

To load the 518 gold human validation benchmark from Hugging Face Hub:

```python
from datasets import load_dataset

# Request access at: https://huggingface.co/datasets/abhishek-040010/smart-turn-hinglish-val
dataset = load_dataset("abhishek-040010/smart-turn-hinglish-val", split="train")
print(f"Loaded {len(dataset)} validation samples.")
```
