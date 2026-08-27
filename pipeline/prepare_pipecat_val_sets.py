"""
pipeline/prepare_pipecat_val_sets.py

Downloads and extracts balanced English and Hindi validation sets directly from the official
pipecat-ai/smart-turn-data-v3.2-test parquet shards without requiring torchcodec.

Saves:
- dataset_smart_turn_hinglish/pipecat_val_eng/manifest.jsonl & audio files (500 clips)
- dataset_smart_turn_hinglish/pipecat_val_hin/manifest.jsonl & audio files (500 clips)
"""

import os
import sys
import io
import json
import soundfile as sf
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prepare_pipecat_val_sets(target_count_per_lang: int = 500):
    repo_id = "pipecat-ai/smart-turn-data-v3.2-test"
    parquet_files = [f"data/train-{i:05d}-of-00010.parquet" for i in range(10)]

    configs = {
        "eng": {
            "out_dir": os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/pipecat_val_eng"),
            "target": target_count_per_lang // 2,
            "counts": {True: 0, False: 0},
            "records": []
        },
        "hin": {
            "out_dir": os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/pipecat_val_hin"),
            "target": target_count_per_lang // 2,
            "counts": {True: 0, False: 0},
            "records": []
        }
    }

    # Create output audio directories
    for lang, cfg in configs.items():
        os.makedirs(os.path.join(cfg["out_dir"], "audio"), exist_ok=True)

    print(f"Streaming and extracting {target_count_per_lang} clips each for English and Hindi from {repo_id}...")

    for shard in parquet_files:
        all_done = all(
            cfg["counts"][True] >= cfg["target"] and cfg["counts"][False] >= cfg["target"]
            for cfg in configs.values()
        )
        if all_done:
            break

        print(f"\nDownloading shard: {shard}...")
        local_parquet = hf_hub_download(repo_id=repo_id, filename=shard, repo_type="dataset")
        df = pd.read_parquet(local_parquet)
        print(f"Loaded shard with {len(df)} rows. Filtering for 'eng' and 'hin'...")

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting clips"):
            lang = str(row.get("language", ""))
            if lang not in configs:
                continue

            cfg = configs[lang]
            label = bool(row["endpoint_bool"])
            if cfg["counts"][label] >= cfg["target"]:
                continue

            try:
                audio_dict = row["audio"]
                if isinstance(audio_dict, dict) and "bytes" in audio_dict and audio_dict["bytes"] is not None:
                    wav, sr = sf.read(io.BytesIO(audio_dict["bytes"]), dtype="float32")
                else:
                    continue

                if wav.ndim > 1:
                    wav = np.mean(wav, axis=-1)

                if len(wav) < 4000 or not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
                    continue

                audio_fn = f"{lang}_{cfg['counts'][label]}_{'complete' if label else 'incomplete'}.flac"
                rel_path = os.path.join("dataset_smart_turn_hinglish", f"pipecat_val_{lang}", "audio", audio_fn)
                abs_path = os.path.join(BASE_DIR, rel_path)

                sf.write(abs_path, wav, 16000)
                cfg["counts"][label] += 1

                record = {
                    "id": f"pipecat_{lang}_{len(cfg['records'])}",
                    "audio_path": rel_path,
                    "endpoint_bool": label,
                    "language": lang,
                    "duration": len(wav) / 16000.0,
                    "dataset": str(row.get("dataset", "pipecat_test")),
                }
                cfg["records"].append(record)

            except Exception as e:
                continue

    # Save manifest files
    for lang, cfg in configs.items():
        manifest_p = os.path.join(cfg["out_dir"], "manifest.jsonl")
        with open(manifest_p, "w", encoding="utf-8") as f:
            for r in cfg["records"]:
                f.write(json.dumps(r) + "\n")
        print(f"[OK] Saved {len(cfg['records'])} balanced records to {manifest_p} (Complete: {cfg['counts'][True]}, Incomplete: {cfg['counts'][False]})")


if __name__ == "__main__":
    prepare_pipecat_val_sets(target_count_per_lang=500)
