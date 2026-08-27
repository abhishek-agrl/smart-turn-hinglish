"""
pipeline/export_onnx.py

Exports trained Hinglish Smart Turn model (Encoder + Head) to ONNX format.
Outputs smart-turn-v3-hinglish.onnx matching the exact Pipecat Smart Turn interface:
Input:  'input_features' -> (batch, 80, 800) float32
Output: 'logits'         -> (batch, 1) float32
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.encoders import get_encoder
from models.heads import build_head

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class EndToEndSmartTurn(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        # input_features: (batch, 80, 800)
        hidden_states = self.encoder(input_features)
        logits = self.head(hidden_states)
        return logits


def export_model():
    parser = argparse.ArgumentParser(description="Export trained model to ONNX")
    parser.add_argument("--encoder", default="whisper-tiny")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output", default="smart-turn-v3-hinglish.onnx")
    args = parser.parse_args()

    ckpt_path = args.checkpoint or os.path.join(BASE_DIR, "checkpoints", f"smart_turn_hinglish_{args.encoder}.pt")
    if not os.path.exists(ckpt_path):
        print(f"Error: checkpoint {ckpt_path} not found. Run train_head.py first.")
        return

    print(f"Loading checkpoint: {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    encoder_obj = get_encoder(args.encoder)
    head_type = ckpt["head_type"]
    input_dim = ckpt["input_dim"]
    params = ckpt.get("params", {})

    head = build_head(head_type=head_type, input_dim=input_dim, **params)
    head.load_state_dict(ckpt["state_dict"])
    head.eval()

    full_model = EndToEndSmartTurn(encoder_obj, head)
    full_model.eval()

    # Dummy input: (1, 80, 800)
    dummy_input = torch.randn(1, 80, 800, dtype=torch.float32)
    with torch.no_grad():
        torch_out = full_model(dummy_input)

    out_onnx_path = os.path.join(BASE_DIR, args.output)
    print(f"Exporting to ONNX: {out_onnx_path} ...")

    torch.onnx.export(
        full_model,
        dummy_input,
        out_onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_features"],
        output_names=["logits"],
        dynamic_axes={
            "input_features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    print("[OK] ONNX export complete. Verifying with ONNXRuntime ...")
    session = ort.InferenceSession(out_onnx_path)
    ort_inputs = {"input_features": dummy_input.numpy()}
    ort_out = session.run(None, ort_inputs)[0]

    np.testing.assert_allclose(torch_out.numpy(), ort_out, rtol=1e-03, atol=1e-04)
    print("Verification SUCCESS: PyTorch and ONNX outputs match perfectly!")
    print(f"Final Model: {out_onnx_path} ({os.path.getsize(out_onnx_path)/(1024*1024):.2f} MB)")
    print(f"Calibrated Threshold: {ckpt.get('optimal_threshold', 0.5):.2f}")


if __name__ == "__main__":
    export_model()
