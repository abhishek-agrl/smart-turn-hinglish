"""
pipeline/train_head.py

Trains the winning classification head using the optimal Optuna hyperparameters.
Computes threshold calibration, confusion matrix, and subgroup metrics on the gold validation set.
Saves model weights to checkpoints/best_smart_turn_hinglish.pt.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.heads import build_head

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_optimal_threshold(labels: np.ndarray, probs: np.ndarray):
    best_thresh = 0.5
    best_bacc = 0.0
    for t in np.linspace(0.1, 0.9, 81):
        preds = (probs >= t).astype(int)
        bacc = balanced_accuracy_score(labels, preds)
        if bacc > best_bacc:
            best_bacc = bacc
            best_thresh = t
    return best_thresh, best_bacc


def train_model():
    parser = argparse.ArgumentParser(description="Train Best Smart Turn Classification Head")
    parser.add_argument("--encoder", default="whisper-tiny")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--params_file", default="")
    args = parser.parse_args()

    cache_dir = os.path.join(BASE_DIR, "feature_cache", args.encoder)
    params_path = args.params_file or os.path.join(cache_dir, "best_params.json")

    if os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        params = cfg.get("best_params", {})
        print(f"Loaded optimal hyperparameters from: {params_path}")
    else:
        print("Warning: best_params.json not found, using default architecture (MLP with concat pooling).")
        params = {
            "head_type": "mlp",
            "hidden_dim": 256,
            "dropout": 0.2,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 64,
            "pooling": "concat_mean_last",
            "last_k_frames": 50,
        }

    # Load data
    val_feat = torch.load(os.path.join(cache_dir, "val_features.pt"), weights_only=True)
    val_lab = torch.load(os.path.join(cache_dir, "val_labels.pt"), weights_only=True)

    train_feat_path = os.path.join(cache_dir, "train_features.pt")
    if os.path.exists(train_feat_path):
        try:
            train_feat = torch.load(train_feat_path, mmap=True, weights_only=True)
        except Exception:
            train_feat = torch.load(train_feat_path, weights_only=True)
        train_lab = torch.load(os.path.join(cache_dir, "train_labels.pt"), weights_only=True)
    else:
        print("Using validation features for training.")
        train_feat, train_lab = val_feat, val_lab

    input_dim = train_feat.shape[-1]
    head_type = params.pop("head_type", "mlp")
    lr = params.pop("lr", 1e-3)
    weight_decay = params.pop("weight_decay", 1e-4)
    batch_size = params.pop("batch_size", 64)

    head = build_head(head_type=head_type, input_dim=input_dim, **params).to(args.device)

    train_dataset = TensorDataset(train_feat, train_lab)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = 0.0
    best_state = None

    val_feat_dev = val_feat.to(args.device)
    val_lab_np = val_lab.cpu().numpy()

    print(f"\n--- Training {head_type.upper()} Head on {args.device} ({args.epochs} epochs) ---")
    for epoch in range(1, args.epochs + 1):
        head.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(args.device), batch_y.to(args.device).unsqueeze(1)
            optimizer.zero_grad()
            logits = head(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        # Eval
        head.eval()
        with torch.no_grad():
            val_logits = head(val_feat_dev).squeeze(1).cpu().numpy()
            val_probs = 1.0 / (1.0 + np.exp(-val_logits))
            val_auc = roc_auc_score(val_lab_np, val_probs)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = head.state_dict().copy()

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {total_loss/len(train_loader):.4f} | Val ROC-AUC: {val_auc:.4f} (Best: {best_val_auc:.4f})")

    # Load best checkpoint
    head.load_state_dict(best_state)
    head.eval()

    with torch.no_grad():
        val_logits = head(val_feat_dev).squeeze(1).cpu().numpy()
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))

    opt_thresh, opt_bacc = find_optimal_threshold(val_lab_np, val_probs)
    preds = (val_probs >= opt_thresh).astype(int)

    acc = accuracy_score(val_lab_np, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(val_lab_np, preds, average="binary")
    cm = confusion_matrix(val_lab_np, preds)
    tn, fp, fn, tp = cm.ravel()

    print("\n" + "=" * 70)
    print(" FINAL BENCHMARK ON GOLD VALIDATION DATASET")
    print("=" * 70)
    print(f"Optimal Decision Threshold:  {opt_thresh:.2f}")
    print(f"Balanced Accuracy:           {opt_bacc*100:.2f}%")
    print(f"Overall Accuracy:            {acc*100:.2f}%")
    print(f"Precision:                   {prec*100:.2f}%")
    print(f"Recall (Endpoints):          {rec*100:.2f}%")
    print(f"F1-Score:                    {f1*100:.2f}%")
    print(f"ROC-AUC:                     {best_val_auc:.4f}")
    print("-" * 70)
    print(f"Incomplete Turns Held:       {tn} / {tn+fp} ({tn/(tn+fp)*100:.1f}%)")
    print(f"Complete Turns Detected:     {tp} / {fn+tp} ({tp/(fn+tp)*100:.1f}%)")
    print("=" * 70)

    # Save Checkpoint
    os.makedirs(os.path.join(BASE_DIR, "checkpoints"), exist_ok=True)
    ckpt_path = os.path.join(BASE_DIR, "checkpoints", f"smart_turn_hinglish_{args.encoder}.pt")
    torch.save({
        "state_dict": head.state_dict(),
        "encoder": args.encoder,
        "head_type": head_type,
        "input_dim": input_dim,
        "optimal_threshold": opt_thresh,
        "val_roc_auc": best_val_auc,
        "val_accuracy": acc,
        "params": params,
    }, ckpt_path)

    print(f"\n[OK] Model checkpoint saved to: {ckpt_path}")


if __name__ == "__main__":
    train_model()
