"""
pipeline/finetune_smart_turn.py

End-to-End Fine-Tuning of Smart Turn with Right-Aligned Terminal Acoustic Pooling.

Fixes & Enhancements:
1. Right-aligned left-padded audio framing (128k samples -> 800 mel frames -> 400 hidden frames):
   Guarantees the speaker's terminal spoken syllable always lands at frame 400.
2. Temporal Conv1D / Attention / Masked-MLP classification heads.
3. Support for Whisper-Tiny (384-dim) and Whisper-Base (512-dim).
4. Differential learning rate with cosine annealing and bfloat16 mixed precision.
5. Automated validation evaluation on the 518-clip gold human benchmark.
6. Export to verified ONNX runtime format.
"""

import os
import sys
import json
import argparse
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import WhisperModel, WhisperFeatureExtractor, get_cosine_schedule_with_warmup
try:
    import onnxruntime as ort
except ImportError:
    ort = None
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from models.heads import build_head


class RightAlignedHinglishDataset(Dataset):
    """
    Loads 16kHz audio and applies right-aligned left-padding.
    Guarantees that the speech utterance ends exactly at the terminal frame (8.0s / frame 400).
    """
    def __init__(self, manifest_path: str, base_dir: str, feature_extractor, max_samples: int = 0):
        self.base_dir = base_dir
        self.fe = feature_extractor
        self.records = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

        if max_samples > 0 and len(self.records) > max_samples:
            import random
            random.seed(42)
            self.records = random.sample(self.records, max_samples)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        audio_path = os.path.join(self.base_dir, r["audio_path"])
        label = 1.0 if r["endpoint_bool"] else 0.0

        try:
            audio, sr = sf.read(audio_path, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            max_samples = 8 * 16000  # 8.0s = 128,000 samples
            if len(audio) < max_samples:
                # Left-pad with zeros so speech ends at the tail
                padded_audio = np.pad(audio, (max_samples - len(audio), 0), mode="constant")
            else:
                padded_audio = audio[-max_samples:]

            # 80-mel log spectrogram (80, 800)
            feats = self.fe(padded_audio, sampling_rate=16000, return_tensors="pt").input_features[0]
            return feats.float(), torch.tensor(label, dtype=torch.float32)

        except Exception as e:
            return torch.zeros((80, 800), dtype=torch.float32), torch.tensor(label, dtype=torch.float32)


class SmartTurnEndToEndModel(nn.Module):
    def __init__(
        self,
        model_name: str = "openai/whisper-tiny",
        head_type: str = "conv1d",
        hidden_dim: int = 128,
        dropout: float = 0.3,
        kernel_size: int = 3,
        num_heads: int = 8,
    ):
        super().__init__()
        whisper = WhisperModel.from_pretrained(model_name)
        self.encoder = whisper.encoder
        embed_dim = whisper.config.d_model  # 384 for tiny, 512 for base

        # Build head from modular catalog
        if head_type == "conv1d":
            self.head = build_head("conv1d", input_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout, kernel_size=kernel_size)
        elif head_type == "attn":
            self.head = build_head("attn", input_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout, num_heads=num_heads)
        else:
            self.head = build_head("mlp", input_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout, pooling="concat_mean_last", last_k_frames=50)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        # input_features: (batch, 80, 800)
        batch_size, n_mels, n_frames = input_features.shape
        if n_frames < 3000:
            padded = torch.nn.functional.pad(input_features, (0, 3000 - n_frames))
        else:
            padded = input_features[:, :, :3000]

        enc_out = self.encoder(padded).last_hidden_state
        # Sliced 400 frames corresponding to 800 mel input frames
        hidden = enc_out[:, :400, :]

        # Forward through classification head
        logits = self.head(hidden)
        return logits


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


def evaluate_on_val(model, val_loader, device: str):
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for feats, labels in val_loader:
            feats = feats.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
                logits = model(feats).squeeze(1).float()
                probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    auc = roc_auc_score(all_labels, all_probs)
    opt_thresh, opt_bacc = find_optimal_threshold(all_labels, all_probs)
    preds = (all_probs >= opt_thresh).astype(int)
    acc = accuracy_score(all_labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, preds, average="binary")
    cm = confusion_matrix(all_labels, preds)
    tn, fp, fn, tp = cm.ravel()
    hold_rate = tn / (tn + fp) * 100.0
    comp_rec = tp / (tp + fn) * 100.0

    return {
        "auc": auc,
        "opt_thresh": opt_thresh,
        "balanced_acc": opt_bacc * 100.0,
        "accuracy": acc * 100.0,
        "precision": prec * 100.0,
        "recall": rec * 100.0,
        "hold_rate": hold_rate,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def export_finetuned_onnx(model, out_path: str):
    model.eval().cpu()
    dummy_input = torch.randn(1, 80, 800, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy_input)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"\nExporting fine-tuned model to ONNX: {out_path} ...")
    torch.onnx.export(
        model,
        dummy_input,
        out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_features"],
        output_names=["logits"],
        dynamic_axes={"input_features": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    if ort is not None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.log_severity_level = 3
        session = ort.InferenceSession(out_path, sess_options=opts)
        ort_out = session.run(None, {"input_features": dummy_input.numpy()})[0]
        np.testing.assert_allclose(torch_out.numpy(), ort_out, rtol=1e-03, atol=1e-04)
        print(f"[OK] ONNX export verified! Model size: {os.path.getsize(out_path)/(1024*1024):.2f} MB")
    else:
        print(f"[OK] ONNX export complete! Model size: {os.path.getsize(out_path)/(1024*1024):.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="End-to-End Fine-Tune Smart Turn on Hinglish")
    parser.add_argument("--model_name", default="openai/whisper-tiny", choices=["openai/whisper-tiny", "openai/whisper-base"])
    parser.add_argument("--head_type", default="conv1d", choices=["conv1d", "attn", "mlp"])
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--kernel_size", type=int, default=3)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--encoder_lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_train_samples", type=int, default=10000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_onnx", default="smart-turn-v3-hinglish-finetuned.onnx")
    parser.add_argument("--out_ckpt", default="checkpoints/smart_turn_v3_hinglish_finetuned.pt")
    args = parser.parse_args()

    print("=" * 70)
    print(f" End-to-End Fine-Tuning Smart Turn ({args.model_name}) with Right-Aligned Framing ")
    print("=" * 70)
    print(f"Backbone:     {args.model_name}")
    print(f"Head:         {args.head_type} (hidden_dim={args.hidden_dim})")
    print(f"Train size:   {args.max_train_samples}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Encoder LR:   {args.encoder_lr} | Head LR: {args.head_lr}")
    print(f"Device:       {args.device}")

    fe = WhisperFeatureExtractor(chunk_length=8)
    train_manifest = os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/train/metadata.jsonl")
    val_manifest = os.path.join(BASE_DIR, "dataset_smart_turn_hinglish/val/metadata.jsonl")

    print("\nLoading datasets...")
    train_ds = RightAlignedHinglishDataset(train_manifest, BASE_DIR, fe, max_samples=args.max_train_samples)
    val_ds = RightAlignedHinglishDataset(val_manifest, BASE_DIR, fe, max_samples=0)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    print(f"Loaded: Train={len(train_ds)} samples, Val={len(val_ds)} samples")

    model = SmartTurnEndToEndModel(
        model_name=args.model_name,
        head_type=args.head_type,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        kernel_size=args.kernel_size,
        num_heads=args.num_heads
    ).to(args.device)

    # Differential parameter groups
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": model.head.parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler('cuda') if args.device == "cuda" else None

    best_auc = 0.0
    best_bacc = 0.0
    best_hold = 0.0
    best_epoch = 0

    print("\nStarting Training & Validation Loop...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for feats, labels in train_loader:
            feats = feats.to(args.device)
            labels = labels.to(args.device).unsqueeze(1)

            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(feats)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(feats)
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        val_res = evaluate_on_val(model, val_loader, args.device)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val AUC: {val_res['auc']:.4f} | "
            f"Val BalancedAcc: {val_res['balanced_acc']:.1f}% | "
            f"Held: {val_res['hold_rate']:.1f}% ({val_res['tn']}/{val_res['tn']+val_res['fp']}) | "
            f"Recall: {val_res['recall']:.1f}% ({val_res['tp']}/{val_res['tp']+val_res['fn']})"
        )

        # Track best model by balanced accuracy and AUC
        if val_res["balanced_acc"] > best_bacc or (val_res["balanced_acc"] == best_bacc and val_res["auc"] > best_auc):
            best_bacc = val_res["balanced_acc"]
            best_auc = val_res["auc"]
            best_hold = val_res["hold_rate"]
            best_epoch = epoch

            os.makedirs(os.path.dirname(os.path.join(BASE_DIR, args.out_ckpt)), exist_ok=True)
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_res": val_res,
                "args": vars(args),
            }, os.path.join(BASE_DIR, args.out_ckpt))

    print("\n" + "=" * 70)
    print(f" Training Complete! Best Epoch: {best_epoch}")
    print(f" Best Val Balanced Accuracy: {best_bacc:.2f}% | Best Hold Rate: {best_hold:.1f}% | ROC-AUC: {best_auc:.4f}")
    print("=" * 70)

    # Load best checkpoint and export to ONNX
    print(f"\nLoading best checkpoint from epoch {best_epoch} for ONNX export...")
    ckpt = torch.load(os.path.join(BASE_DIR, args.out_ckpt), weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    export_finetuned_onnx(model, os.path.join(BASE_DIR, args.out_onnx))


if __name__ == "__main__":
    main()
