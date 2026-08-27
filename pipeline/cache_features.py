"""
pipeline/cache_features.py

High-Speed GPU/CPU Feature Caching Script.
Extracts sequence representations for all audio clips across train and val splits
using a frozen encoder and saves them to disk.
"""

import os
import sys
import json
import argparse
import soundfile as sf
import numpy as np
import torch
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.encoders import get_encoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_split_records(manifest_path: str):
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def cache_split(encoder, split_name: str, manifest_path: str, out_dir: str, device: str = "cuda", batch_size: int = 32, max_samples: int = 0):
    records = load_split_records(manifest_path)
    if max_samples > 0 and len(records) > max_samples:
        comp = [r for r in records if r.get("endpoint_bool", False)]
        incomp = [r for r in records if not r.get("endpoint_bool", False)]
        n_half = max_samples // 2
        import random
        random.seed(42)
        sampled_comp = random.sample(comp, min(len(comp), n_half))
        sampled_incomp = random.sample(incomp, min(len(incomp), n_half))
        records = sampled_comp + sampled_incomp
        random.shuffle(records)

    print(f"\n--- Caching {split_name} split ({len(records)} records) ---")

    all_features = []
    all_labels = []
    valid_ids = []

    # Batch audio feature extraction
    batch_audio_inputs = []
    batch_labels = []
    batch_ids = []

    encoder.to(device)
    encoder.eval()

    for r in tqdm(records, desc=f"Extracting {split_name}"):
        audio_path = os.path.join(BASE_DIR, r["audio_path"])
        if not os.path.exists(audio_path):
            continue

        try:
            audio, sr = sf.read(audio_path, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            # Pre-extract input features (e.g. 80-mel spectrogram or raw waveform)
            input_feat = encoder.extract_features_from_audio(audio)
            batch_audio_inputs.append(input_feat)
            batch_labels.append(1.0 if r["endpoint_bool"] else 0.0)
            batch_ids.append(r["id"])

            if len(batch_audio_inputs) == batch_size:
                batch_tensor = torch.cat(batch_audio_inputs, dim=0).to(device)
                with torch.no_grad():
                    hidden = encoder(batch_tensor).cpu()
                all_features.append(hidden)
                all_labels.extend(batch_labels)
                valid_ids.extend(batch_ids)

                batch_audio_inputs = []
                batch_labels = []
                batch_ids = []

        except Exception as e:
            print(f"Error processing {audio_path}: {e}")

    # Remainder batch
    if batch_audio_inputs:
        batch_tensor = torch.cat(batch_audio_inputs, dim=0).to(device)
        with torch.no_grad():
            hidden = encoder(batch_tensor).cpu()
        all_features.append(hidden)
        all_labels.extend(batch_labels)
        valid_ids.extend(batch_ids)

    features_tensor = torch.cat(all_features, dim=0).float()
    labels_tensor = torch.tensor(all_labels, dtype=torch.float32)

    os.makedirs(out_dir, exist_ok=True)
    feat_file = os.path.join(out_dir, f"{split_name}_features.pt")
    label_file = os.path.join(out_dir, f"{split_name}_labels.pt")
    ids_file = os.path.join(out_dir, f"{split_name}_ids.json")

    torch.save(features_tensor, feat_file)
    torch.save(labels_tensor, label_file)
    with open(ids_file, "w", encoding="utf-8") as f:
        json.dump(valid_ids, f)

    print(f"[OK] Saved {split_name}: Features shape={features_tensor.shape}, Labels={labels_tensor.shape}")
    print(f"  -> {feat_file}")


def main():
    parser = argparse.ArgumentParser(description="Pre-extract and cache representations")
    parser.add_argument("--encoder", default="all", choices=["whisper-tiny", "whisper-base", "mms-300m", "all"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--val_manifest", default="dataset_smart_turn_hinglish/val/metadata.jsonl")
    parser.add_argument("--train_manifest", default="dataset_smart_turn_hinglish/train/metadata.jsonl")
    parser.add_argument("--max_train_samples", type=int, default=10000, help="Max train samples to cache (default: 10k)")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    encoders_to_run = ["whisper-base", "whisper-tiny"] if args.encoder == "all" else [args.encoder]

    val_manifest = os.path.join(BASE_DIR, args.val_manifest) if not os.path.isabs(args.val_manifest) else args.val_manifest
    train_manifest = os.path.join(BASE_DIR, args.train_manifest) if not os.path.isabs(args.train_manifest) else args.train_manifest

    for enc_name in encoders_to_run:
        print(f"\n=======================================================")
        print(f" Loading Encoder: {enc_name} on {args.device}")
        print(f"=======================================================")
        encoder = get_encoder(enc_name)
        cache_dir = os.path.join(BASE_DIR, "feature_cache", enc_name)

        # Cache validation split (518 samples)
        if os.path.exists(val_manifest):
            cache_split(encoder, "val", val_manifest, cache_dir, device=args.device, batch_size=args.batch_size, max_samples=0)
        else:
            print(f"Validation manifest not found: {val_manifest}")

        # Cache train split (10,000 samples)
        if os.path.exists(train_manifest):
            cache_split(encoder, "train", train_manifest, cache_dir, device=args.device, batch_size=args.batch_size, max_samples=args.max_train_samples)
        else:
            print(f"Train manifest not found: {train_manifest}")

        # Free GPU memory before loading next encoder
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
