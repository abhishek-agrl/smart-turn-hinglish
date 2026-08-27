"""
pipeline/evaluate_all_heads_multi_val.py

Evaluates:
1. Stock Pipecat Smart-turn-v3.2
2. Finetuned Pipecat Head (fine-tuned on 10k Hinglish)
3. Whisper-Tiny + Linear (Pipecat MLP config)
4. Whisper-Tiny + BiLSTM Head
5. Whisper-Tiny + Conv1D Head
6. Whisper-Tiny + Learned Attention Head

Across 3 Validation Datasets:
A. Gold Hinglish Human Dataset (518 clips)
B. Official Pipecat English Validation Set (500 clips)
C. Official Pipecat Hindi Validation Set (500 clips)

Outputs:
- Confusion Matrices (for best tau on each dataset)
- ROC Curves across all datasets
- Balanced Accuracy, Incomplete Hold Rate, Complete Recall comparison tables.
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_fscore_support
)
from transformers import WhisperModel, WhisperFeatureExtractor
import onnxruntime as ort
from huggingface_hub import hf_hub_download

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from models.heads import MLPHead, BiLSTMHead, Conv1DHead, SimpleAttentionHead

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def find_optimal_threshold(labels: np.ndarray, probs: np.ndarray):
    best_thresh = 0.5
    best_bacc = 0.0
    for t in np.linspace(0.05, 0.95, 181):
        preds = (probs >= t).astype(int)
        bacc = balanced_accuracy_score(labels, preds)
        if bacc > best_bacc:
            best_bacc = bacc
            best_thresh = t
    return best_thresh, best_bacc


def load_dataset_audio_and_mels(manifest_path: str, fe, encoder, device="cuda"):
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    labels = np.array([1.0 if r["endpoint_bool"] else 0.0 for r in records], dtype=np.float32)
    mels = []

    for r in records:
        audio_path = os.path.join(BASE_DIR, r["audio_path"])
        audio, sr = sf.read(audio_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        max_samples = 8 * 16000
        if len(audio) < max_samples:
            padded_audio = np.pad(audio, (max_samples - len(audio), 0), mode="constant")
        else:
            padded_audio = audio[-max_samples:]

        feat = fe(padded_audio, sampling_rate=16000, return_tensors="np").input_features[0].astype(np.float32)
        mels.append(feat)

    mels_tensor = np.stack(mels, axis=0)  # (N, 80, 800)

    # Extract 400-frame hidden states using Whisper-Tiny encoder
    encoder.eval().to(device)
    hidden_batches = []
    bs = 64
    for i in range(0, len(mels_tensor), bs):
        batch_mels = torch.from_numpy(mels_tensor[i:i+bs]).to(device)
        padded_inp = torch.nn.functional.pad(batch_mels, (0, 3000 - batch_mels.shape[2]))
        with torch.no_grad():
            enc_out = encoder(padded_inp).last_hidden_state[:, :400, :].cpu()
        hidden_batches.append(enc_out)

    hidden_tensor = torch.cat(hidden_batches, dim=0)  # (N, 400, 384)
    return mels_tensor, hidden_tensor, labels


def evaluate_model_predictions(name: str, labels: np.ndarray, probs: np.ndarray, forced_tau: float = None):
    auc = roc_auc_score(labels, probs)
    opt_t, opt_bacc = find_optimal_threshold(labels, probs)
    eval_t = forced_tau if forced_tau is not None else opt_t

    preds = (probs >= eval_t).astype(int)
    acc = accuracy_score(labels, preds)
    bacc = balanced_accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    hold_rate = tn / (tn + fp) * 100.0
    comp_recall = tp / (tp + fn) * 100.0

    return {
        "name": name,
        "auc": auc,
        "opt_thresh": opt_t,
        "eval_thresh": eval_t,
        "bacc": bacc * 100.0,
        "acc": acc * 100.0,
        "hold_rate": hold_rate,
        "comp_recall": comp_recall,
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "probs": probs,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 85)
    print(f" Multi-Dataset Comprehensive Benchmark across All Heads on {device} ")
    print("=" * 85)

    fe = WhisperFeatureExtractor(chunk_length=8)
    whisper = WhisperModel.from_pretrained("openai/whisper-tiny")
    encoder = whisper.encoder

    # Load 3 Validation Datasets
    datasets = {
        "Hinglish (Gold Human, 518)": os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/val/metadata.jsonl"),
        "Pipecat English (Test, 500)": os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/pipecat_val_eng/manifest.jsonl"),
        "Pipecat Hindi (Test, 500)": os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/pipecat_val_hin/manifest.jsonl"),
    }

    cached_data = {}
    for d_name, manifest_p in datasets.items():
        print(f"\nProcessing audio & representations for {d_name}...")
        mels, hiddens, labs = load_dataset_audio_and_mels(manifest_p, fe, encoder, device=device)
        cached_data[d_name] = {"mels": mels, "hiddens": hiddens, "labels": labs}
        print(f"  [OK] Ready: Mels={mels.shape}, Hiddens={hiddens.shape}, Labels={labs.shape} (Complete={int(sum(labs))}, Incomplete={int(len(labs)-sum(labs))})")

    # Load All 6 Models
    heads_dir = os.path.join(BASE_DIR, "feature_cache/whisper-tiny/heads")

    # 1. Stock Pipecat ONNX
    v32_path = hf_hub_download(repo_id="pipecat-ai/smart-turn-v3", filename="smart-turn-v3.2-cpu.onnx")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    sess_v32 = ort.InferenceSession(v32_path, sess_options=opts)

    # 2. Heads
    heads = {}

    # Linear / MLP Head (Pipecat config)
    h_lin = MLPHead(input_dim=384, hidden_dim=256, dropout=0.2, pooling="concat_mean_last", last_k_frames=50)
    h_lin.load_state_dict(torch.load(os.path.join(heads_dir, "linear_pipecat.pt"), map_location="cpu", weights_only=False)["state_dict"])
    heads["Whisper-Tiny + Linear (Pipecat MLP)"] = h_lin.eval()

    # BiLSTM Head
    h_lstm = BiLSTMHead(input_dim=384, hidden_dim=128, dropout=0.3, num_layers=1)
    h_lstm.load_state_dict(torch.load(os.path.join(heads_dir, "bilstm.pt"), map_location="cpu", weights_only=False)["state_dict"])
    heads["Whisper-Tiny + BiLSTM"] = h_lstm.eval()

    # Conv1D Head
    h_conv = Conv1DHead(input_dim=384, hidden_dim=128, dropout=0.3, kernel_size=3)
    h_conv.load_state_dict(torch.load(os.path.join(heads_dir, "conv1d.pt"), map_location="cpu", weights_only=False)["state_dict"])
    heads["Whisper-Tiny + Conv1D"] = h_conv.eval()

    # Attention Head
    h_attn = SimpleAttentionHead(input_dim=384, hidden_dim=256, dropout=0.2)
    h_attn.load_state_dict(torch.load(os.path.join(heads_dir, "attention.pt"), map_location="cpu", weights_only=False)["state_dict"])
    heads["Whisper-Tiny + Attention Head"] = h_attn.eval()

    # Fine-Tuned Pipecat Head
    h_ft = MLPHead(input_dim=384, hidden_dim=256, dropout=0.2, pooling="concat_mean_last", last_k_frames=50)
    h_ft.load_state_dict(torch.load(os.path.join(heads_dir, "finetuned_pipecat_head.pt"), map_location="cpu", weights_only=False)["state_dict"])
    heads["Fine-Tuned Pipecat Head"] = h_ft.eval()

    all_dataset_results = {}

    for d_name, d_dict in cached_data.items():
        print("\n" + "=" * 90)
        print(f" BENCHMARK RESULTS FOR: {d_name} ")
        print("=" * 90)

        mels = d_dict["mels"]
        hiddens = d_dict["hiddens"]
        labs = d_dict["labels"]
        dataset_results = []

        # 1. Stock Pipecat v3.2
        out_v32 = sess_v32.run(None, {sess_v32.get_inputs()[0].name: mels})[0].squeeze()
        p_v32 = out_v32 if np.all((out_v32 >= 0.0) & (out_v32 <= 1.0)) else 1.0 / (1.0 + np.exp(-out_v32))
        res_v32 = evaluate_model_predictions("Stock Pipecat v3.2", labs, p_v32)
        dataset_results.append(res_v32)

        # 2. PyTorch Heads
        for m_name, head_mod in heads.items():
            with torch.no_grad():
                logits = head_mod(hiddens).squeeze(1).numpy()
                probs = 1.0 / (1.0 + np.exp(-logits))
            res = evaluate_model_predictions(m_name, labs, probs)
            dataset_results.append(res)

        all_dataset_results[d_name] = dataset_results

        print(f"{'Model Architecture':<42} | {'ROC-AUC':<8} | {'Best Tau':<8} | {'Incomp Held':<12} | {'Comp Recall':<12} | {'Bal Acc':<8}")
        print("-" * 96)
        for r in dataset_results:
            print(f"{r['name']:<42} | {r['auc']:<8.4f} | {r['opt_thresh']:<8.2f} | {r['hold_rate']:>5.1f}% ({r['tn']:>3}/{r['tn']+r['fp']}) | {r['comp_recall']:>5.1f}% ({r['tp']:>3}/{r['tp']+r['fn']}) | {r['bacc']:>5.1f}%")

    # ---------------------------------------------------------
    # Plot 1: 3x6 Grid of Confusion Matrices for All Datasets & Models
    # ---------------------------------------------------------
    tag_map = {
        "Hinglish (Gold Human, 518)": "hinglish",
        "Pipecat English (Test, 500)": "pipecat_english",
        "Pipecat Hindi (Test, 500)": "pipecat_hindi",
    }
    for d_name, d_res in all_dataset_results.items():
        clean_tag = tag_map.get(d_name, "dataset")
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        for idx, r in enumerate(d_res[:6]):
            ax = axes[idx]
            sns.heatmap(
                r["cm"],
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                ax=ax,
                annot_kws={"size": 14, "weight": "bold"},
                xticklabels=["Incomplete", "Complete"],
                yticklabels=["Incomplete", "Complete"],
            )
            ax.set_title(
                f"{r['name']}\nBest Tau: {r['opt_thresh']:.2f} | Held: {r['hold_rate']:.1f}% | Rec: {r['comp_recall']:.1f}% | BalAcc: {r['bacc']:.1f}%",
                fontsize=11,
                fontweight="bold",
                pad=8
            )
            ax.set_ylabel("True Label", fontsize=10, fontweight="bold")
            ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")

        plt.suptitle(f"Confusion Matrices (Optimal Tau) — {d_name}", fontsize=15, fontweight="bold", y=1.02)
        plt.tight_layout()
        cm_path = os.path.join(ASSETS_DIR, f"confusion_matrices_{clean_tag}.png")
        plt.savefig(cm_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[OK] Saved Confusion Matrices for {d_name} to: {cm_path}")

    # ---------------------------------------------------------
    # Plot 2: 3-Panel Side-by-Side ROC Curves
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
    colors = ["#2b5c8f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for d_idx, (d_name, d_res) in enumerate(all_dataset_results.items()):
        ax = axes[d_idx]
        labs = cached_data[d_name]["labels"]

        for idx, r in enumerate(d_res):
            fpr, tpr, _ = roc_curve(labs, r["probs"])
            ax.plot(fpr, tpr, label=f"{r['name']} ({r['auc']:.3f})", color=colors[idx % len(colors)], linewidth=2.0)

        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance (0.500)")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.02])
        ax.set_xlabel("False Positive Rate (1 - Hold Rate)", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Positive Rate (Complete Recall)", fontsize=11, fontweight="bold")
        ax.set_title(f"{d_name}\nROC Curves", fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.suptitle("Empirical ROC Curves Across Validation Benchmarks (Hinglish, English, Hindi)", fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    roc_multi_path = os.path.join(ASSETS_DIR, "roc_curves_multi_dataset.png")
    plt.savefig(roc_multi_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved Multi-Dataset ROC Curves to: {roc_multi_path}")

    # ---------------------------------------------------------
    # Plot 3: Balanced Accuracy Grouped Bar Chart
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 7))
    model_names = [r["name"] for r in list(all_dataset_results.values())[0]]
    n_models = len(model_names)
    n_datasets = len(all_dataset_results)

    x = np.arange(n_models)
    bar_width = 0.25
    ds_colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    for d_idx, (d_name, d_res) in enumerate(all_dataset_results.items()):
        baccs = [r["bacc"] for r in d_res]
        offset = (d_idx - 1) * bar_width
        rects = ax.bar(x + offset, baccs, bar_width, label=d_name, color=ds_colors[d_idx], edgecolor="#333333")
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("Balanced Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title("Balanced Accuracy Across Validation Sets by Model Architecture (Best Tau)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=10)
    ax.set_ylim([0, 105])
    ax.legend(fontsize=11)
    plt.tight_layout()
    bacc_path = os.path.join(ASSETS_DIR, "balanced_accuracy_comparison.png")
    plt.savefig(bacc_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved Balanced Accuracy chart to: {bacc_path}")


if __name__ == "__main__":
    main()
