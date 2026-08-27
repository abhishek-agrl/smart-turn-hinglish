"""
pipeline/train_attention_head.py

Trains Learned Attention Pooling Heads on frozen Whisper representations.

Architecture:
  - Input: (batch, 400, dim) [400 time frames from 8s left-padded audio]
  - Attention Pool: score = Linear(dim, 1) -> weights = softmax(score, dim=1) -> weighted sum (batch, dim)
  - Head: LayerNorm(dim) -> Linear(dim, hidden_dim) -> GELU() -> Dropout(p) -> Linear(hidden_dim, 1)

Runs on cached 10k training representations and evaluates against the 518 gold human validation benchmark.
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from models.heads import SimpleAttentionHead

try:
    from transformers import WhisperModel
    import onnxruntime as ort
except ImportError:
    ort = None


class SmartTurnAttentionFullModel(nn.Module):
    """Full End-to-End ONNX exportable model with frozen Whisper encoder + Attention head."""
    def __init__(self, model_name: str, head: SimpleAttentionHead):
        super().__init__()
        whisper = WhisperModel.from_pretrained(model_name)
        self.encoder = whisper.encoder
        self.head = head
        self.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        # input_features: (batch, 80, 800)
        n_frames = input_features.shape[2]
        if n_frames < 3000:
            padded = torch.nn.functional.pad(input_features, (0, 3000 - n_frames))
        else:
            padded = input_features[:, :, :3000]

        enc_out = self.encoder(padded).last_hidden_state  # (batch, 1500, dim)
        hidden = enc_out[:, :400, :]  # (batch, 400, dim)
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


def evaluate_head(head, val_features, val_labels, device: str = "cuda"):
    head.eval()
    val_feat_dev = val_features.to(device)
    val_lab_np = val_labels.cpu().numpy()

    with torch.no_grad():
        logits = head(val_feat_dev).squeeze(1).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))

    auc = roc_auc_score(val_lab_np, probs)
    opt_t, opt_bacc = find_optimal_threshold(val_lab_np, probs)

    preds_50 = (probs >= 0.50).astype(int)
    cm_50 = confusion_matrix(val_lab_np, preds_50)
    tn_50, fp_50, fn_50, tp_50 = cm_50.ravel()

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
        "hold_50": tn_50 / (tn_50 + fp_50) * 100.0,
        "recall_50": tp_50 / (tp_50 + fn_50) * 100.0,
        "cm_opt": cm_opt,
        "probs": probs,
        "labels": val_lab_np,
    }


def train_single_run(train_feat, train_lab, val_feat, val_lab, dim: int, hidden_dim: int, lr: float, wd: float, drop: float, bs: int, epochs: int, device: str):
    head = SimpleAttentionHead(input_dim=dim, hidden_dim=hidden_dim, dropout=drop).to(device)
    loader = DataLoader(TensorDataset(train_feat, train_lab), batch_size=bs, shuffle=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_state = None

    for ep in range(epochs):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(head(bx), by)
            loss.backward()
            optimizer.step()

        res = evaluate_head(head, val_feat, val_lab, device)
        if res["auc"] > best_auc:
            best_auc = res["auc"]
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    final_res = evaluate_head(head, val_feat, val_lab, device)
    return head, final_res


def export_to_onnx(model_name: str, head: SimpleAttentionHead, out_onnx_path: str):
    print(f"\nExporting Full End-to-End ONNX Model ({model_name} + AttentionHead) to: {out_onnx_path}...")
    full_model = SmartTurnAttentionFullModel(model_name, head.cpu()).eval()
    dummy_input = torch.randn(1, 80, 800, dtype=torch.float32)

    with torch.no_grad():
        torch_out = full_model(dummy_input)

    os.makedirs(os.path.dirname(out_onnx_path) if os.path.dirname(out_onnx_path) else ".", exist_ok=True)
    torch.onnx.export(
        full_model,
        dummy_input,
        out_onnx_path,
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
        sess = ort.InferenceSession(out_onnx_path, sess_options=opts)
        ort_out = sess.run(None, {"input_features": dummy_input.numpy()})[0]
        np.testing.assert_allclose(torch_out.numpy(), ort_out, rtol=1e-3, atol=1e-4)
        print(f"[OK] ONNX export verified successfully! File size: {os.path.getsize(out_onnx_path)/(1024*1024):.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Train Learned Attention Pooling Head on Frozen Whisper")
    parser.add_argument("--encoder", default="whisper-tiny", choices=["whisper-tiny", "whisper-base", "all"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    encoders = ["whisper-tiny", "whisper-base"] if args.encoder == "all" else [args.encoder]

    for enc_name in encoders:
        cache_dir = os.path.join(BASE_DIR, "feature_cache", enc_name)
        train_feat_path = os.path.join(cache_dir, "train_features.pt")
        val_feat_path = os.path.join(cache_dir, "val_features.pt")

        if not os.path.exists(train_feat_path) or not os.path.exists(val_feat_path):
            print(f"Error: Cached features not found in {cache_dir}. Run cache_features.py first.")
            continue

        print("\n" + "=" * 80)
        print(f" Training Learned Attention Pooling Head on Frozen {enc_name} (Left-Padded) ")
        print("=" * 80)

        train_feat = torch.load(train_feat_path, weights_only=True)
        train_lab = torch.load(os.path.join(cache_dir, "train_labels.pt"), weights_only=True)
        val_feat = torch.load(val_feat_path, weights_only=True)
        val_lab = torch.load(os.path.join(cache_dir, "val_labels.pt"), weights_only=True)

        dim = train_feat.shape[-1]
        print(f"Loaded: Train={train_feat.shape}, Val={val_feat.shape}, Feature Dim={dim}")

        # Grid search over candidate hyperparameter sets
        candidates = [
            {"hidden_dim": 128, "lr": 1e-3, "wd": 1e-2, "drop": 0.2, "bs": 64, "epochs": 15},
            {"hidden_dim": 128, "lr": 5e-4, "wd": 1e-3, "drop": 0.3, "bs": 128, "epochs": 15},
            {"hidden_dim": 256, "lr": 1e-3, "wd": 1e-2, "drop": 0.2, "bs": 64, "epochs": 15},
            {"hidden_dim": 128, "lr": 2e-3, "wd": 1e-2, "drop": 0.2, "bs": 128, "epochs": 20},
            {"hidden_dim": 256, "lr": 5e-4, "wd": 1e-4, "drop": 0.3, "bs": 128, "epochs": 20},
        ]

        best_auc = 0.0
        best_head = None
        best_res = None
        best_cfg = None

        print("\nRunning hyperparameter search for Attention Head...")
        for i, cfg in enumerate(candidates, 1):
            head, res = train_single_run(
                train_feat, train_lab, val_feat, val_lab,
                dim=dim, hidden_dim=cfg["hidden_dim"], lr=cfg["lr"], wd=cfg["wd"],
                drop=cfg["drop"], bs=cfg["bs"], epochs=cfg["epochs"], device=args.device
            )
            print(f"  [Candidate {i:02d}] LR={cfg['lr']}, Hidden={cfg['hidden_dim']}, Drop={cfg['drop']}, BS={cfg['bs']} -> Val AUC: {res['auc']:.4f} | Balanced Acc: {res['balanced_acc']:.1f}% | Held: {res['hold_opt']:.1f}%")

            if res["auc"] > best_auc:
                best_auc = res["auc"]
                best_head = head
                best_res = res
                best_cfg = cfg

        print("\n" + "-" * 80)
        print(f" Best Configuration for {enc_name} + Attention Head:")
        print(f"   Hyperparameters: {best_cfg}")
        print(f"   Validation ROC-AUC:         {best_res['auc']:.4f}")
        print(f"   Optimal Threshold (tau*):   {best_res['opt_thresh']:.2f}")
        print(f"   Incomplete Hold Rate (TNR): {best_res['hold_opt']:.1f}%")
        print(f"   Complete Turn Recall (TPR): {best_res['recall_opt']:.1f}%")
        print(f"   Balanced Accuracy:          {best_res['balanced_acc']:.2f}%")
        print("-" * 80)

        # Save checkpoint
        ckpt_path = os.path.join(cache_dir, "best_attention_head.pt")
        torch.save({
            "state_dict": best_head.state_dict(),
            "cfg": best_cfg,
            "res": {k: v for k, v in best_res.items() if k not in ("probs", "labels", "cm_opt")},
            "input_dim": dim,
            "encoder": enc_name,
        }, ckpt_path)
        print(f"Saved checkpoint to: {ckpt_path}")

        # Export full ONNX model
        model_hf_id = "openai/whisper-tiny" if "tiny" in enc_name else "openai/whisper-base"
        onnx_name = f"smart-turn-v3-hinglish-{enc_name}-attention.onnx"
        export_to_onnx(model_hf_id, best_head, os.path.join(BASE_DIR, onnx_name))


if __name__ == "__main__":
    main()
