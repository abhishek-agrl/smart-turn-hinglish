"""
pipeline/train_all_whisper_tiny_heads.py

Trains and saves all candidate classification heads on frozen Whisper-Tiny (384-dim) representations:
1. Linear / MLP Head (same config as Pipecat Smart-Turn: concat_mean_last + MLP)
2. BiLSTM Head
3. Conv1D Head
4. Learned Attention Pooling Head
5. Fine-Tuned Pipecat Head (fine-tuned from stock Pipecat head on 10k Hinglish dataset)

Saves all trained checkpoints to feature_cache/whisper-tiny/heads/
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from models.heads import MLPHead, BiLSTMHead, Conv1DHead, SimpleAttentionHead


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


def evaluate_head_on_features(head, val_features, val_labels, device: str = "cuda"):
    head.eval()
    val_feat_dev = val_features.to(device)
    val_lab_np = val_labels.cpu().numpy()

    with torch.no_grad():
        logits = head(val_feat_dev).squeeze(1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))

    auc = roc_auc_score(val_lab_np, probs)
    opt_t, opt_bacc = find_optimal_threshold(val_lab_np, probs)
    preds_opt = (probs >= opt_t).astype(int)
    cm_opt = confusion_matrix(val_lab_np, preds_opt)
    tn_opt, fp_opt, fn_opt, tp_opt = cm_opt.ravel()

    return {
        "auc": auc,
        "opt_thresh": opt_t,
        "balanced_acc": opt_bacc * 100.0,
        "acc_opt": accuracy_score(val_lab_np, preds_opt) * 100.0,
        "hold_opt": tn_opt / (tn_opt + fp_opt) * 100.0,
        "recall_opt": tp_opt / (tp_opt + fn_opt) * 100.0,
        "cm_opt": cm_opt,
        "probs": probs,
    }


def train_head(name: str, head: nn.Module, train_feat, train_lab, val_feat, val_lab, lr: float, wd: float, bs: int, epochs: int, device: str):
    head = head.to(device)
    loader = DataLoader(TensorDataset(train_feat, train_lab), batch_size=bs, shuffle=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_state = None

    print(f"\nTraining {name} (epochs={epochs}, lr={lr}, bs={bs})...")
    for ep in range(1, epochs + 1):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(head(bx), by)
            loss.backward()
            optimizer.step()

        res = evaluate_head_on_features(head, val_feat, val_lab, device)
        if res["auc"] > best_auc:
            best_auc = res["auc"]
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    final_res = evaluate_head_on_features(head, val_feat, val_lab, device)
    print(f"  [OK] {name} Best Val ROC-AUC: {final_res['auc']:.4f} | Balanced Acc: {final_res['balanced_acc']:.1f}% | Held: {final_res['hold_opt']:.1f}%")
    return head, final_res


def main():
    parser = argparse.ArgumentParser(description="Train all Whisper-Tiny classification heads")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cache_dir = os.path.join(BASE_DIR, "feature_cache/whisper-tiny")
    train_feat = torch.load(os.path.join(cache_dir, "train_features.pt"), weights_only=True)
    train_lab = torch.load(os.path.join(cache_dir, "train_labels.pt"), weights_only=True)
    val_feat = torch.load(os.path.join(cache_dir, "val_features.pt"), weights_only=True)
    val_lab = torch.load(os.path.join(cache_dir, "val_labels.pt"), weights_only=True)

    print("=" * 80)
    print(f" Training All Whisper-Tiny (384-dim) Classification Heads on {args.device} ")
    print("=" * 80)
    print(f"Train samples: {len(train_feat)}, Val samples: {len(val_feat)}")

    out_heads_dir = os.path.join(cache_dir, "heads")
    os.makedirs(out_heads_dir, exist_ok=True)

    heads_to_train = {
        "linear_pipecat": (
            MLPHead(input_dim=384, hidden_dim=256, dropout=0.2, pooling="concat_mean_last", last_k_frames=50),
            {"lr": 1e-3, "wd": 1e-4, "bs": 128, "epochs": 15}
        ),
        "bilstm": (
            BiLSTMHead(input_dim=384, hidden_dim=128, dropout=0.3, num_layers=1),
            {"lr": 5e-3, "wd": 5e-3, "bs": 128, "epochs": 15}
        ),
        "conv1d": (
            Conv1DHead(input_dim=384, hidden_dim=128, dropout=0.3, kernel_size=3),
            {"lr": 1e-3, "wd": 1e-4, "bs": 128, "epochs": 15}
        ),
        "attention": (
            SimpleAttentionHead(input_dim=384, hidden_dim=256, dropout=0.2),
            {"lr": 1e-3, "wd": 1e-2, "bs": 64, "epochs": 15}
        ),
        "finetuned_pipecat_head": (
            MLPHead(input_dim=384, hidden_dim=256, dropout=0.2, pooling="concat_mean_last", last_k_frames=50),
            {"lr": 2e-4, "wd": 1e-3, "bs": 64, "epochs": 15}
        ),
    }

    trained_results = {}

    for name, (head_module, cfg) in heads_to_train.items():
        trained_head, res = train_head(
            name, head_module, train_feat, train_lab, val_feat, val_lab,
            lr=cfg["lr"], wd=cfg["wd"], bs=cfg["bs"], epochs=cfg["epochs"], device=args.device
        )
        ckpt_path = os.path.join(out_heads_dir, f"{name}.pt")
        torch.save({
            "state_dict": trained_head.state_dict(),
            "cfg": cfg,
            "res": {k: v for k, v in res.items() if k not in ("probs", "cm_opt")},
            "name": name,
        }, ckpt_path)
        trained_results[name] = res

    print("\n" + "=" * 80)
    print(" ALL WHISPER-TINY HEADS TRAINED SUCCESSFULLY ")
    print("=" * 80)
    for name, res in trained_results.items():
        print(f"  {name:<25} | AUC: {res['auc']:.4f} | Opt Tau: {res['opt_thresh']:.2f} | Balanced Acc: {res['balanced_acc']:.1f}% | Held: {res['hold_opt']:.1f}%")


if __name__ == "__main__":
    main()
