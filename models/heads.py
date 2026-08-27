"""
models/heads.py

Modular Classification Heads for Turn-Taking Prediction.
All heads receive sequence embeddings (batch, time_steps, input_dim) and output logits (batch, 1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseClassificationHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class MLPHead(BaseClassificationHead):
    """
    Pipecat-style MLP Head with configurable temporal pooling (mean, max, last_k).
    """
    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        pooling: str = "mean",  # 'mean', 'max', 'last_k', 'concat_mean_last'
        last_k_frames: int = 50,  # ~1.0 second of context
    ):
        super().__init__(input_dim)
        self.pooling = pooling
        self.last_k_frames = last_k_frames

        in_features = input_dim * 2 if pooling == "concat_mean_last" else input_dim

        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time_steps, input_dim)
        if self.pooling == "mean":
            pooled = x.mean(dim=1)
        elif self.pooling == "max":
            pooled = x.max(dim=1).values
        elif self.pooling == "last_k":
            pooled = x[:, -self.last_k_frames:, :].mean(dim=1)
        elif self.pooling == "concat_mean_last":
            mean_pool = x.mean(dim=1)
            last_pool = x[:, -self.last_k_frames:, :].mean(dim=1)
            pooled = torch.cat([mean_pool, last_pool], dim=-1)
        else:
            pooled = x.mean(dim=1)

        return self.net(pooled)


class AttentionPoolingHead(BaseClassificationHead):
    """
    Learned Multi-Head / Self-Attention Temporal Pooling.
    Learns attention weights across time frames to focus on hesitation and turn-ending moments.
    """
    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        num_heads: int = 4,
    ):
        super().__init__(input_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.query_token = nn.Parameter(torch.randn(1, 1, input_dim))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        q = self.query_token.expand(batch_size, -1, -1)
        attn_out, _ = self.attn(q, x, x)
        pooled = attn_out.squeeze(1)
        return self.mlp(pooled)


class Conv1DHead(BaseClassificationHead):
    """
    1D Temporal Convolutional Head.
    Applies temporal kernels (e.g. 3, 5 frames) to track pitch/prosodic contour slopes over time.
    """
    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        kernel_size: int = 5,
    ):
        super().__init__(input_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time_steps, input_dim) -> transpose to (batch, input_dim, time_steps)
        x_trans = x.transpose(1, 2)
        conv_out = self.conv(x_trans).squeeze(-1)
        return self.fc(conv_out)


class BiLSTMHead(BaseClassificationHead):
    """
    Bi-directional LSTM Head.
    Models sequential temporal transitions leading into silence.
    """
    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        num_layers: int = 1,
    ):
        super().__init__(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (hn, _) = self.lstm(x)
        # Concat last forward and first backward hidden states
        last_forward = out[:, -1, :out.size(2)//2]
        first_backward = out[:, 0, out.size(2)//2:]
        pooled = torch.cat([last_forward, first_backward], dim=-1)
        return self.fc(pooled)


class SimpleAttentionHead(BaseClassificationHead):
    """
    Direct attention weighted pooling over time steps + LayerNorm MLP head.
    """
    def __init__(self, input_dim: int = 384, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__(input_dim)
        self.score = nn.Linear(input_dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x), dim=1)
        pooled = (w * x).sum(dim=1)
        return self.head(pooled)


def build_head(head_type: str, input_dim: int = 384, **kwargs) -> BaseClassificationHead:
    if head_type == "mlp":
        mlp_kwargs = {k: v for k, v in kwargs.items() if k in ("hidden_dim", "dropout", "pooling", "last_k_frames")}
        return MLPHead(input_dim=input_dim, **mlp_kwargs)
    elif head_type in ("attention", "attn", "simple_attention"):
        attn_kwargs = {k: v for k, v in kwargs.items() if k in ("hidden_dim", "dropout")}
        return SimpleAttentionHead(input_dim=input_dim, **attn_kwargs)
    elif head_type in ("multihead_attn", "mha"):
        mha_kwargs = {k: v for k, v in kwargs.items() if k in ("hidden_dim", "dropout", "num_heads")}
        return AttentionPoolingHead(input_dim=input_dim, **mha_kwargs)
    elif head_type == "conv1d":
        conv_kwargs = {k: v for k, v in kwargs.items() if k in ("hidden_dim", "dropout", "kernel_size")}
        return Conv1DHead(input_dim=input_dim, **conv_kwargs)
    elif head_type == "bilstm":
        lstm_kwargs = {k: v for k, v in kwargs.items() if k in ("hidden_dim", "dropout", "num_layers")}
        return BiLSTMHead(input_dim=input_dim, **lstm_kwargs)
    else:
        raise ValueError(f"Unknown head type: {head_type}")
