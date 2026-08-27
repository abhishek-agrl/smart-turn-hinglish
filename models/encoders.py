"""
models/encoders.py

Unified audio encoders for Smart Turn representation extraction.
Supports:
- openai/whisper-tiny (384 hidden dim, ~8M params) - Official Pipecat Smart Turn v3 backbone
- openai/whisper-base (512 hidden dim, ~20M params)
- facebook/mms-300m (1024 hidden dim, Multilingual speech)
"""

import torch
import torch.nn as nn
import numpy as np
from transformers import WhisperModel, WhisperFeatureExtractor, Wav2Vec2Model, AutoFeatureExtractor


class BaseAudioEncoder(nn.Module):
    def __init__(self, model_name: str, hidden_dim: int):
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = hidden_dim

    def forward(self, x):
        raise NotImplementedError


class WhisperEncoder(BaseAudioEncoder):
    def __init__(self, model_name: str = "openai/whisper-tiny"):
        dim = 512 if "base" in model_name else 384
        super().__init__(model_name, hidden_dim=dim)
        whisper = WhisperModel.from_pretrained(model_name)
        self.encoder = whisper.encoder
        self.feature_extractor = WhisperFeatureExtractor(chunk_length=8)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def extract_features_from_audio(self, audio_array: np.ndarray) -> torch.Tensor:
        """Process 16kHz audio into (1, 80, 800) log-mel spectrogram with LEFT-PADDING (right-alignment)."""
        max_samples = 8 * 16000  # 128,000 samples = 8.0s
        if len(audio_array) < max_samples:
            audio_array = np.pad(audio_array, (max_samples - len(audio_array), 0), mode="constant")
        else:
            audio_array = audio_array[-max_samples:]
        feats = self.feature_extractor(audio_array, sampling_rate=16000, return_tensors="pt").input_features
        return feats.float()

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_features: (batch, 80, 800)
        Returns:
            last_hidden_state: (batch, 400, hidden_dim)
        """
        batch_size, n_mels, n_frames = input_features.shape
        if n_frames < 3000:
            padded_input = torch.nn.functional.pad(input_features, (0, 3000 - n_frames))
        else:
            padded_input = input_features[:, :, :3000]

        with torch.no_grad():
            out = self.encoder(padded_input)
            target_frames = n_frames // 2
            return out.last_hidden_state[:, :target_frames, :]


class Wav2Vec2Encoder(BaseAudioEncoder):
    def __init__(self, model_name: str = "facebook/mms-300m"):
        dim = 1024 if "300m" in model_name or "large" in model_name else 768
        super().__init__(model_name, hidden_dim=dim)
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def extract_features_from_audio(self, audio_array: np.ndarray) -> torch.Tensor:
        """Process 16kHz audio into raw normalized waveform with LEFT-PADDING (right-alignment)."""
        max_samples = 8 * 16000
        if len(audio_array) < max_samples:
            audio_array = np.pad(audio_array, (max_samples - len(audio_array), 0), mode="constant")
        else:
            audio_array = audio_array[-max_samples:]
        inputs = self.feature_extractor(audio_array, sampling_rate=16000, return_tensors="pt")
        return inputs.input_values.float()

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_values: (batch, sequence_length)
        Returns:
            last_hidden_state: (batch, time_steps, hidden_dim)
        """
        with torch.no_grad():
            out = self.model(input_values)
            return out.last_hidden_state


def get_encoder(encoder_name: str = "whisper-tiny"):
    if encoder_name == "whisper-tiny":
        return WhisperEncoder("openai/whisper-tiny")
    elif encoder_name == "whisper-base":
        return WhisperEncoder("openai/whisper-base")
    elif encoder_name in ["mms-300m", "wav2vec2"]:
        return Wav2Vec2Encoder("facebook/mms-300m")
    else:
        raise ValueError(f"Unknown encoder: {encoder_name}")
