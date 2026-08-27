"""
pipeline/optuna_search.py

Hyperparameter & Architecture Optimization using Optuna.
Optimizes for Validation ROC-AUC & Balanced Accuracy across modular heads.
Loads a fast 10,000 in-memory contiguous proxy dataset to eliminate all NFS/disk I/O.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import optuna
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.heads import build_head

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cached_data(cache_dir: str, max_train_samples: int = 10000):
    val_feat = torch.load(os.path.join(cache_dir, "val_features.pt"), weights_only=True)
    val_lab = torch.load(os.path.join(cache_dir, "val_labels.pt"), weights_only=True)

    train_feat_path = os.path.join(cache_dir, "train_features.pt")
    if os.path.exists(train_feat_path):
        train_feat_mmap = torch.load(train_feat_path, mmap=True, weights_only=True)
        train_lab_all = torch.load(os.path.join(cache_dir, "train_labels.pt"), weights_only=True)

        total_n = len(train_feat_mmap)
        n_samples = min(total_n, max_train_samples)
        print(f"Loading {n_samples} representative samples into physical RAM to eliminate disk I/O...")

        # Deterministic reproducible random subset
        g = torch.Generator().manual_seed(42)
        indices = torch.randperm(total_n, generator=g)[:n_samples]
        train_feat = train_feat_mmap[indices].clone().contiguous()
        train_lab = train_lab_all[indices].clone().contiguous()
        print(f"In-memory tensor ready: shape={train_feat.shape} ({train_feat.element_size() * train_feat.nelement() / (1024*1024):.2f} MB)")
    else:
        print("Warning: train_features.pt not found. Using 80/20 split of validation features for search.")
        n_val = len(val_feat)
        perm = torch.randperm(n_val)
        split = int(0.8 * n_val)
        train_feat, train_lab = val_feat[perm[:split]], val_lab[perm[:split]]
        val_feat, val_lab = val_feat[perm[split:]], val_lab[perm[split:]]

    return train_feat, train_lab, val_feat, val_lab


def train_and_eval_trial(
    head,
    train_loader,
    val_features,
    val_labels,
    lr: float,
    weight_decay: float,
    epochs: int = 8,
    device: str = "cuda",
    trial: optuna.Trial = None,
):
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0

    val_feat_dev = val_features.to(device)
    val_lab_np = val_labels.cpu().numpy()

    for epoch in range(epochs):
        head.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            logits = head(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        # Validation eval
        head.eval()
        with torch.no_grad():
            val_logits = head(val_feat_dev).squeeze(1).cpu().numpy()
            val_probs = 1.0 / (1.0 + np.exp(-val_logits))
            val_auc = roc_auc_score(val_lab_np, val_probs)

        if val_auc > best_auc:
            best_auc = val_auc

        if trial is not None:
            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return best_auc


def objective(trial, train_feat, train_lab, val_feat, val_lab, input_dim: int, device: str):
    head_type = trial.suggest_categorical("head_type", ["mlp", "attention", "conv1d", "bilstm"])
    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256, 512])
    dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.1)
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])

    extra_kwargs = {}
    if head_type == "mlp":
        extra_kwargs["pooling"] = trial.suggest_categorical("pooling", ["mean", "max", "last_k", "concat_mean_last"])
        extra_kwargs["last_k_frames"] = trial.suggest_categorical("last_k_frames", [25, 50, 100])
    elif head_type == "attention":
        extra_kwargs["num_heads"] = trial.suggest_categorical("num_heads", [2, 4, 8])
    elif head_type == "conv1d":
        extra_kwargs["kernel_size"] = trial.suggest_categorical("kernel_size", [3, 5, 7])
    elif head_type == "bilstm":
        extra_kwargs["num_layers"] = trial.suggest_categorical("num_layers", [1, 2])

    head = build_head(
        head_type=head_type,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        **extra_kwargs
    )

    train_dataset = TensorDataset(train_feat, train_lab)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )

    val_auc = train_and_eval_trial(
        head=head,
        train_loader=train_loader,
        val_features=val_feat,
        val_labels=val_lab,
        lr=lr,
        weight_decay=weight_decay,
        epochs=8,
        device=device,
        trial=trial,
    )
    return val_auc


def main():
    parser = argparse.ArgumentParser(description="Optuna Hyperparameter Search for Smart Turn Heads")
    parser.add_argument("--encoder", default="whisper-tiny")
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--max_samples", type=int, default=10000, help="Number of training samples in proxy subset")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cache_dir = os.path.join(BASE_DIR, "feature_cache", args.encoder)
    if not os.path.exists(cache_dir):
        print(f"Error: Cache directory not found: {cache_dir}. Run cache_features.py first.")
        return

    print(f"Loading cached features from {cache_dir} (proxy subset={args.max_samples})...")
    train_feat, train_lab, val_feat, val_lab = load_cached_data(cache_dir, max_train_samples=args.max_samples)
    input_dim = train_feat.shape[-1]
    print(f"Loaded train: {train_feat.shape}, val: {val_feat.shape}, feature dim={input_dim}")

    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )

    print(f"\nStarting Optuna Study ({args.n_trials} trials) on {args.device}...")
    study.optimize(
        lambda trial: objective(trial, train_feat, train_lab, val_feat, val_lab, input_dim, args.device),
        n_trials=args.n_trials
    )

    print("\n" + "=" * 60)
    print(f" Optuna Search Complete! Best Validation ROC-AUC: {study.best_value:.4f}")
    print("=" * 60)
    print("Best Hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    out_file = os.path.join(cache_dir, "best_params.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "best_val_roc_auc": study.best_value,
            "best_params": study.best_params,
            "encoder": args.encoder,
            "input_dim": input_dim
        }, f, indent=2)

    print(f"\nSaved best configuration to: {out_file}")

    # Retrain best head on full 10k cached training set and save checkpoint
    print("\nRetraining best head on full cached training set...")
    p = study.best_params
    extra = {}
    if p["head_type"] == "mlp":
        extra["pooling"] = p.get("pooling", "concat_mean_last")
        extra["last_k_frames"] = p.get("last_k_frames", 50)
    elif p["head_type"] in ("attention", "attn"):
        pass
    elif p["head_type"] == "multihead_attn":
        extra["num_heads"] = p.get("num_heads", 4)
    elif p["head_type"] == "conv1d":
        extra["kernel_size"] = p.get("kernel_size", 3)
    elif p["head_type"] == "bilstm":
        extra["num_layers"] = p.get("num_layers", 1)

    best_head = build_head(
        head_type=p["head_type"],
        input_dim=input_dim,
        hidden_dim=p["hidden_dim"],
        dropout=p["dropout"],
        **extra
    ).to(args.device)

    train_loader = DataLoader(
        TensorDataset(train_feat, train_lab),
        batch_size=p["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(best_head.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()

    best_head.train()
    for ep in range(12):
        for bx, by in train_loader:
            bx, by = bx.to(args.device), by.to(args.device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(best_head(bx), by)
            loss.backward()
            optimizer.step()

    ckpt_path = os.path.join(cache_dir, "best_head.pt")
    torch.save({
        "state_dict": best_head.state_dict(),
        "params": p,
        "input_dim": input_dim,
        "encoder": args.encoder
    }, ckpt_path)
    print(f"[OK] Trained and saved best head checkpoint to: {ckpt_path}")


if __name__ == "__main__":
    main()
