"""Exact LSTMMusicGenerator implementation recovered from AI_Music_Generation_Project.ipynb (Cell 14)."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn

ARCHITECTURE_AVAILABLE: bool = True
MODEL_KEY: str = "lstm"


class LSTMMusicGenerator(nn.Module):
    """Recurrent symbolic music generator matching `checkpoints/lstm_best.pt`."""

    def __init__(self, hidden_size: int = 256) -> None:
        super().__init__()

        self.pitch_embedding = nn.Embedding(88, 32)
        self.duration_embedding = nn.Embedding(101, 32)  # 1-indexed tokens 1..100 (0 reserved)
        self.velocity_embedding = nn.Embedding(16, 16)
        self.time_embedding = nn.Embedding(201, 32)

        self.input_projection = nn.Linear(112, 128)

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )

        self.dropout = nn.Dropout(0.2)

        self.pitch_head = nn.Linear(hidden_size, 88)
        self.duration_head = nn.Linear(hidden_size, 100)  # predicts 0..99 (add +1 for token 1..100)
        self.velocity_head = nn.Linear(hidden_size, 16)
        self.time_head = nn.Linear(hidden_size, 201)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        pitch = self.pitch_embedding(x[:, :, 0])
        duration = self.duration_embedding(x[:, :, 1])
        velocity = self.velocity_embedding(x[:, :, 2])
        time = self.time_embedding(x[:, :, 3])

        combined = torch.cat([pitch, duration, velocity, time], dim=-1)
        combined = torch.relu(self.input_projection(combined))

        output, _ = self.lstm(combined)
        output = self.dropout(output)

        return {
            "pitch": self.pitch_head(output),
            "duration": self.duration_head(output),
            "velocity": self.velocity_head(output),
            "time": self.time_head(output),
        }


def build_model(checkpoint_obj: Any, device: str = "cpu") -> LSTMMusicGenerator:
    """Instantiate LSTMMusicGenerator and load checkpoint with strict=True compatibility."""
    model = LSTMMusicGenerator().to(device)
    state_dict = checkpoint_obj["model_state_dict"] if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj else checkpoint_obj
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def predict_next_logits(
    model: LSTMMusicGenerator,
    event_sequence: Sequence[Tuple[int, int, int, int]],
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Run one inference forward pass and return next-step logits for each attribute."""
    context = torch.as_tensor(event_sequence, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(context)
    return {key: value[0, -1, :] for key, value in outputs.items()}
