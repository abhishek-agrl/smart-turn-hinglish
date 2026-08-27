"""
evaluate_smart_turn.py

Evaluates Pipecat Smart Turn v3 models on the gold human-annotated Hinglish validation dataset.
Computes:
- Overall Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix
- Sub-breakdowns: Adult vs Children, Midfillers, Endfillers
- Error analysis on misclassified turns
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from typing import List, Dict
import onnxruntime as ort
from transformers import WhisperFeatureExtractor
from huggingface_hub import hf_hub_download
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

VAL_MANIFEST = "dataset_smart_turn_hinglish/val/metadata.jsonl"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    {"name": "Smart Turn v3.2", "file": "smart-turn-v3.2-cpu.onnx"},
    {"name": "Smart Turn v3.1", "file": "smart-turn-v3.1-cpu.onnx"},
    {"name": "Smart Turn v3.0", "file": "smart-turn-v3.0.onnx"},
]


def load_model(filename: str):
    path = hf_hub_download("pipecat-ai/smart-turn-v3", filename=filename)
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
    return session


def load_dataset(manifest_path: str):
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def run_benchmark():
    records = load_dataset(VAL_MANIFEST)
    print(f"Loaded {len(records)} gold validation records.")

    fe = WhisperFeatureExtractor(chunk_length=8)

    # Pre-extract audio features
    print("Pre-processing audio waveforms (16kHz, chunk=8s) ...")
    audio_features = []
    labels = []
    valid_records = []

    for r in records:
        audio_path = os.path.join(BASE_DIR, r["audio_path"])
        if not os.path.exists(audio_path):
            print(f"Warning: file not found {audio_path}")
            continue

        audio, sr = sf.read(audio_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Truncate to last 8s if longer
        max_samples = 8 * 16000
        if len(audio) > max_samples:
            audio = audio[-max_samples:]

        feats = fe(audio, sampling_rate=16000, return_tensors="np").input_features
        feats = feats.astype(np.float32)

        audio_features.append(feats)
        labels.append(1 if r["endpoint_bool"] else 0)
        valid_records.append(r)

    labels = np.array(labels)
    print(f"Total evaluated samples: {len(labels)} (Complete: {sum(labels)}, Incomplete: {len(labels)-sum(labels)})\n")

    results_summary = []

    for m in MODELS:
        print(f"Evaluating {m['name']} ({m['file']}) ...")
        session = load_model(m["file"])

        probs = []
        preds = []

        for feats in audio_features:
            logits = session.run(None, {"input_features": feats})[0]
            logit = float(logits[0][0])
            prob = 1.0 / (1.0 + np.exp(-logit))
            probs.append(prob)
            preds.append(1 if prob >= 0.5 else 0)

        probs = np.array(probs)
        preds = np.array(preds)

        acc = accuracy_score(labels, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
        auc = roc_auc_score(labels, probs)
        cm = confusion_matrix(labels, preds)  # [[TN, FP], [FN, TP]]
        tn, fp, fn, tp = cm.ravel()

        results_summary.append({
            "model": m["name"],
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "probs": probs,
            "preds": preds,
        })

    # Print Table
    print("\n" + "=" * 80)
    print(" " * 22 + "PIPECAT SMART TURN BENCHMARK ON HINGLISH VAL")
    print("=" * 80)
    print(f"{'Model':<18} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<8}")
    print("-" * 80)
    for res in results_summary:
        print(
            f"{res['model']:<18} | {res['accuracy']*100:>8.2f}% | {res['precision']*100:>8.2f}% | "
            f"{res['recall']*100:>8.2f}% | {res['f1']*100:>8.2f}% | {res['auc']:>8.3f}"
        )
    print("=" * 80)

    # Detailed metrics on best model
    best = results_summary[0]
    print(f"\n[Detail] Confusion Matrix for {best['model']}:")
    print(f"  True Negatives (Incomplete correctly held):   {best['tn']:>4} / {best['tn']+best['fp']}")
    print(f"  False Positives (Incomplete cut off early):   {best['fp']:>4}  (False endpoint rate: {best['fp']/(best['tn']+best['fp'])*100:.1f}%)")
    print(f"  False Negatives (Complete held as pause):     {best['fn']:>4}  (Unnecessary delay rate: {best['fn']/(best['fn']+best['tp'])*100:.1f}%)")
    print(f"  True Positives (Complete correctly detected): {best['tp']:>4} / {best['fn']+best['tp']}")

    # Subgroup breakdown
    print(f"\n[Subgroup Analysis on {best['model']}]:")
    
    # 1. Adult vs Child
    adult_mask = np.array([r.get("source") == "hiacc-adult" for r in valid_records])
    child_mask = np.array([r.get("source") == "hiacc-children" for r in valid_records])
    
    if np.any(adult_mask):
        acc_adult = accuracy_score(labels[adult_mask], best["preds"][adult_mask])
        print(f"  - Adult Speech ({np.sum(adult_mask)} clips):    Accuracy = {acc_adult*100:.2f}%")
    if np.any(child_mask):
        acc_child = accuracy_score(labels[child_mask], best["preds"][child_mask])
        print(f"  - Child Speech ({np.sum(child_mask)} clips):    Accuracy = {acc_child*100:.2f}%")

    # 2. Fillers
    midfiller_mask = np.array([r.get("midfiller", False) for r in valid_records])
    endfiller_mask = np.array([r.get("endfiller", False) for r in valid_records])
    
    if np.any(midfiller_mask):
        acc_mid = accuracy_score(labels[midfiller_mask], best["preds"][midfiller_mask])
        print(f"  - Mid-Turn Fillers ({np.sum(midfiller_mask)} clips): Accuracy = {acc_mid*100:.2f}%")
    if np.any(endfiller_mask):
        acc_end = accuracy_score(labels[endfiller_mask], best["preds"][endfiller_mask])
        print(f"  - End-Turn Fillers ({np.sum(endfiller_mask)} clips): Accuracy = {acc_end*100:.2f}%")

    # Error analysis: samples where model failed
    print("\n" + "=" * 80)
    print(" SAMPLE MISCLASSIFICATIONS (ERROR ANALYSIS)")
    print("=" * 80)

    print("\n1. False Endpoints (Speaker hesitated / paused, but model thought turn ended):")
    false_endpoints = [
        (valid_records[i], best["probs"][i])
        for i in range(len(valid_records))
        if labels[i] == 0 and best["preds"][i] == 1
    ]
    for r, p in false_endpoints[:5]:
        print(f"  [{r['id']}] (Prob={p:.2f}) \"{r['spoken_text']}\"")

    print("\n2. False Hesitations (Speaker finished speaking, but model thought speaker is pausing):")
    false_pauses = [
        (valid_records[i], best["probs"][i])
        for i in range(len(valid_records))
        if labels[i] == 1 and best["preds"][i] == 0
    ]
    for r, p in false_pauses[:5]:
        print(f"  [{r['id']}] (Prob={p:.2f}) \"{r['spoken_text']}\"")


if __name__ == "__main__":
    run_benchmark()
