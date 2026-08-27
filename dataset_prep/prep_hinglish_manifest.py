"""
dataset_prep/prep_hinglish_manifest.py

Prepares a balanced Hinglish conversational turn-detection manifest from
Abhishekcr448/Hinglish-Everyday-Conversations-1M following the Smart Turn v2/v3 methodology.

Generates:
- 50% Complete Turns (Statements, Questions, and Turns with Mid-Turn Fillers)
- 50% Incomplete Turns (Conjunction Slices, Trailing Fillers, and Mid-Word Cutoffs)
- Balanced Voice & Rate Distribution (hi-IN-MadhurNeural & hi-IN-SwaraNeural, -10% to +10% rate)
"""

import os
import re
import sys
import json
import uuid
import random
import argparse
from typing import List, Dict
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Extended Hinglish Filler Lexicon
MID_FILLERS = [
    "um", "uh", "umm", "uhh", "hmm", "er",
    "matlab", "mtlb", "actually", "basically", "like", "you know", "i mean",
    "dekho", "arre", "yaar", "suno", "waise", "socho"
]

TRAILING_FILLERS = [
    "um...", "uh...", "umm...", "uhh...", "hmm...", "er...",
    "matlab...", "mtlb...", "actually...", "basically...", "like...", "you know...", "i mean...",
    "dekho na...", "arre yaar...", "socha tha ki...", "waise...", "such bataun toh...",
    "wait...", "lagta hai ki...", "mtlb yaani..."
]

TRAILING_CONJUNCTIONS = [
    "agar", "jab", "kyunki", "kyuki", "lekin", "par", "magar", "aur", "ya", "toh", "to", "ki", "k",
    "because", "but", "and", "or", "so", "if", "when", "while", "although", "since"
]

VOICES = ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]
RATES = ["-10%", "+0%", "+10%"]


def clean_text(text: str) -> str:
    """Clean raw social/chat artifacts while preserving punctuation and casing."""
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
    text = re.sub(r'[^\w\s\.,!\?\'\"\-\;]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def create_midfiller_turn(sentence: str) -> str:
    """Insert a natural mid-turn thinking filler with comma pause cues."""
    words = sentence.split()
    if len(words) < 5:
        return sentence
    insert_pos = random.randint(2, len(words) - 2)
    filler = random.choice(MID_FILLERS)
    return " ".join(words[:insert_pos]) + f", {filler}, " + " ".join(words[insert_pos:])


def create_conjunction_slice(sentence: str):
    """Slice after a connective conjunction with trailing ellipsis."""
    words = sentence.split()
    if len(words) < 6:
        return None
    for i in range(len(words) // 3, len(words) - 1):
        w_clean = words[i].lower().strip(".,!?;:")
        if w_clean in TRAILING_CONJUNCTIONS:
            sliced = " ".join(words[:i + 1]).rstrip(".,!?;:") + "..."
            return sliced
    return None


def create_trailing_filler(sentence: str) -> str:
    """Slice sentence midway and append trailing thinking filler."""
    words = sentence.split()
    cut_idx = random.randint(len(words) // 3, max(len(words) // 3 + 1, int(len(words) * 0.75)))
    base = " ".join(words[:cut_idx]).rstrip(".,!?;:")
    filler = random.choice(TRAILING_FILLERS)
    return f"{base}, {filler}"


def create_interword_cutoff(sentence: str) -> str:
    """Cut off sentence midway at word boundary."""
    words = sentence.split()
    cut_idx = random.randint(len(words) // 3, max(len(words) // 3 + 1, int(len(words) * 0.7)))
    return " ".join(words[:cut_idx]).rstrip(".,!?;:") + "..."


def main():
    parser = argparse.ArgumentParser(description="Generate Hinglish Text Manifest for Smart Turn Synthesis")
    parser.add_argument("--num_samples", type=int, default=10000, help="Total target sentences (50/50 split)")
    parser.add_argument("--output_file", default="dataset_prep/hinglish_manifest.jsonl")
    parser.add_argument("--min_chars", type=int, default=60)
    parser.add_argument("--max_chars", type=int, default=240)
    args = parser.parse_args()

    target_per_class = args.num_samples // 2
    out_path = os.path.join(BASE_DIR, args.output_file) if not os.path.isabs(args.output_file) else args.output_file
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"Loading Abhishekcr448/Hinglish-Everyday-Conversations-1M...")
    ds = load_dataset("Abhishekcr448/Hinglish-Everyday-Conversations-1M", split="train", streaming=True)

    complete_records = []
    incomplete_records = []

    print(f"Extracting {args.num_samples} balanced turns ({target_per_class} complete, {target_per_class} incomplete)...")

    for row in ds:
        raw_text = row.get("text", "")
        if not (args.min_chars <= len(raw_text) <= args.max_chars):
            continue

        text = clean_text(raw_text)
        if len(text.split()) < 7:
            continue

        voice = random.choice(VOICES)
        rate = random.choice(RATES)

        # 1. Complete Turn Candidate
        if len(complete_records) < target_per_class:
            if random.random() < 0.35:
                comp_text = create_midfiller_turn(text)
                c_type = "complete_midfiller"
            else:
                comp_text = text if text.endswith(('.', '?', '!')) else text + "."
                c_type = "complete_statement"

            complete_records.append({
                "id": str(uuid.uuid4())[:12],
                "text": comp_text,
                "endpoint_bool": True,
                "category": "complete",
                "subtype": c_type,
                "voice": voice,
                "rate": rate,
            })

        # 2. Incomplete Turn Candidate
        if len(incomplete_records) < target_per_class:
            r_val = random.random()
            if r_val < 0.40:
                inc_text = create_conjunction_slice(text)
                i_type = "incomplete_conjunction_slice"
                if not inc_text:
                    inc_text = create_trailing_filler(text)
                    i_type = "incomplete_trailing_filler"
            elif r_val < 0.70:
                inc_text = create_trailing_filler(text)
                i_type = "incomplete_trailing_filler"
            else:
                inc_text = create_interword_cutoff(text)
                i_type = "incomplete_cutoff"

            incomplete_records.append({
                "id": str(uuid.uuid4())[:12],
                "text": inc_text,
                "endpoint_bool": False,
                "category": "incomplete",
                "subtype": i_type,
                "voice": voice,
                "rate": rate,
            })

        if len(complete_records) >= target_per_class and len(incomplete_records) >= target_per_class:
            break

    all_records = complete_records + incomplete_records
    random.seed(42)
    random.shuffle(all_records)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nManifest successfully created: {out_path}")
    print(f"  Total Turns:      {len(all_records)}")
    print(f"  Complete Turns:   {len(complete_records)} (50%)")
    print(f"  Incomplete Turns: {len(incomplete_records)} (50%)")


if __name__ == "__main__":
    main()
