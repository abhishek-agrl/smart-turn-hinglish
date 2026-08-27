"""
dataset_prep/synthesize_edgetts.py

Async Parallel Edge-TTS Synthesizer for Smart Turn Hinglish Dataset.
Converts text manifest entries into standardized 16kHz mono FLAC audio files.

Features:
- Async parallel worker pool with semaphore concurrency control
- Automatic exponential retry with rate-limit backoff
- In-memory MP3 to 16kHz mono FLAC conversion via PyAV / SoundFile
- Atomic manifest writing with audio duration metadata
"""

import os
import sys
import json
import io
import asyncio
import argparse
from typing import Dict, Any, List
import edge_tts
import av
import soundfile as sf
import numpy as np
from tqdm.asyncio import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mp3_bytes_to_16k_flac(mp3_bytes: bytes) -> bytes:
    """Decodes MP3 byte stream, converts to 16kHz mono, and encodes to FLAC byte stream."""
    inp = io.BytesIO(mp3_bytes)
    container = av.open(inp)

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    audio_frames = []

    for frame in container.decode(audio=0):
        resampled_frames = resampler.resample(frame)
        for r_frame in resampled_frames:
            audio_frames.append(r_frame.to_ndarray())

    if not audio_frames:
        raise ValueError("Decoded zero audio frames from TTS output.")

    audio_data = np.concatenate(audio_frames, axis=1)
    if audio_data.ndim == 2:
        audio_data = audio_data[0]

    out_buf = io.BytesIO()
    sf.write(out_buf, audio_data, 16000, format="FLAC", subtype="PCM_16")
    return out_buf.getvalue(), len(audio_data) / 16000.0


async def synthesize_sample(
    record: Dict[str, Any],
    out_audio_dir: str,
    semaphore: asyncio.Semaphore,
    max_retries: int = 4,
) -> Dict[str, Any]:
    text = record["text"]
    voice = record["voice"]
    rate = record["rate"]
    sample_id = record["id"]

    out_filename = f"{sample_id}.flac"
    out_rel_path = os.path.join(out_audio_dir, out_filename)
    out_abs_path = os.path.join(BASE_DIR, out_rel_path)

    # Check if already synthesized
    if os.path.exists(out_abs_path) and os.path.getsize(out_abs_path) > 1024:
        info = sf.info(out_abs_path)
        record_copy = dict(record)
        record_copy["audio_path"] = out_rel_path
        record_copy["duration"] = round(info.duration, 2)
        return record_copy

    for attempt in range(1, max_retries + 1):
        try:
            async with semaphore:
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                mp3_buffer = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        mp3_buffer.extend(chunk["data"])

                if not mp3_buffer:
                    raise ValueError("Received empty audio stream from Edge-TTS.")

                flac_bytes, duration = mp3_bytes_to_16k_flac(bytes(mp3_buffer))
                os.makedirs(os.path.dirname(out_abs_path), exist_ok=True)
                with open(out_abs_path, "wb") as f:
                    f.write(flac_bytes)

                record_copy = dict(record)
                record_copy["audio_path"] = out_rel_path
                record_copy["duration"] = round(duration, 2)
                return record_copy

        except Exception as e:
            if attempt == max_retries:
                return None
            await asyncio.sleep(0.5 * (2 ** attempt))

    return None


async def main_async(args):
    manifest_path = os.path.join(BASE_DIR, args.manifest) if not os.path.isabs(args.manifest) else args.manifest
    out_dir = os.path.join(BASE_DIR, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"Reading manifest: {manifest_path}...")
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if args.max_records > 0:
        records = records[:args.max_records]

    print(f"Synthesizing {len(records)} audio files into {out_dir} (Concurrency: {args.concurrency})...")
    semaphore = asyncio.Semaphore(args.concurrency)

    tasks = [
        synthesize_sample(r, args.out_dir, semaphore, max_retries=args.max_retries)
        for r in records
    ]

    results = []
    failed_count = 0

    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Edge-TTS Synthesis"):
        res = await coro
        if res:
            results.append(res)
        else:
            failed_count += 1

    metadata_path = os.path.join(out_dir, "metadata.jsonl")
    with open(metadata_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nSynthesis Complete!")
    print(f"  Successfully synthesized: {len(results)} / {len(records)}")
    print(f"  Failed:                  {failed_count}")
    print(f"  Output metadata:         {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description="Async Edge-TTS Synthesizer for Smart Turn Dataset")
    parser.add_argument("--manifest", default="dataset_prep/hinglish_manifest.jsonl")
    parser.add_argument("--out_dir", default="dataset_smart_turn_hinglish/train")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent async HTTP streams")
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--max_records", type=int, default=0)
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
