"""Exact TransformerMusicGenerator implementation recovered from AI_Music_Generation_Project.ipynb (Cell 26)."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn

ARCHITECTURE_AVAILABLE: bool = True
MODEL_KEY: str = "transformer"


class TransformerMusicGenerator(nn.Module):
    """Causal Transformer symbolic music generator matching `checkpoints/transformer_best.pt`."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_dim: int = 512,
        max_seq_len: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.pitch_embedding = nn.Embedding(88, 32)
        self.duration_embedding = nn.Embedding(101, 32)  # 1-indexed tokens 1..100 (0 reserved)
        self.velocity_embedding = nn.Embedding(16, 16)
        self.time_embedding = nn.Embedding(201, 32)

        self.input_projection = nn.Linear(112, hidden_dim)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.input_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.final_norm = nn.LayerNorm(hidden_dim)

        self.pitch_head = nn.Linear(hidden_dim, 88)
        self.duration_head = nn.Linear(hidden_dim, 100)  # predicts 0..99 (add +1 for token 1..100)
        self.velocity_head = nn.Linear(hidden_dim, 16)
        self.time_head = nn.Linear(hidden_dim, 201)

        causal_mask = torch.triu(
            torch.ones(max_seq_len, max_seq_len),
            diagonal=1,
        ).bool()
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, seq_len, _ = x.shape

        pitch = self.pitch_embedding(x[:, :, 0])
        duration = self.duration_embedding(x[:, :, 1])
        velocity = self.velocity_embedding(x[:, :, 2])
        time = self.time_embedding(x[:, :, 3])

        combined = torch.cat([pitch, duration, velocity, time], dim=-1)
        combined = self.input_projection(combined)

        positions = torch.arange(seq_len, device=x.device)
        combined = combined + self.position_embedding(positions).unsqueeze(0)
        combined = self.input_dropout(combined)

        output = self.transformer(
            combined,
            mask=self.causal_mask[:seq_len, :seq_len],
        )
        output = self.final_norm(output)

        return {
            "pitch": self.pitch_head(output),
            "duration": self.duration_head(output),
            "velocity": self.velocity_head(output),
            "time": self.time_head(output),
        }


def build_model(checkpoint_obj: Any, device: str = "cpu") -> TransformerMusicGenerator:
    """Instantiate TransformerMusicGenerator and load checkpoint with strict=True compatibility."""
    model = TransformerMusicGenerator().to(device)
    state_dict = checkpoint_obj["model_state_dict"] if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj else checkpoint_obj
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def predict_next_logits(
    model: TransformerMusicGenerator,
    event_sequence: Sequence[Tuple[int, int, int, int]],
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Run one inference forward pass and return next-step logits for each attribute."""
    context = torch.as_tensor(event_sequence, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(context)
    return {key: value[0, -1, :] for key, value in outputs.items()}
