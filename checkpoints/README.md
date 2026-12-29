# Pretrained Model Checkpoints

Place your four trained PyTorch checkpoint files inside this directory using these exact filenames:

- `lstm_best.pt` — Trained LSTM model checkpoint
- `transformer_best.pt` — Trained Transformer model checkpoint
- `hybrid_best.pt` — Trained Hybrid LSTM-Transformer model checkpoint
- `hybrid_weighted_best.pt` — Trained Weighted Hybrid LSTM-Transformer model checkpoint

## Important Notes

1. **No fake checkpoints are included.** This application is strictly inference-only and will not create, substitute, or retrain models.
2. **Exact Colab architectures required.** Alongside these `.pt` checkpoint files, the matching PyTorch model definitions from your original Colab notebook must be placed into:
   - `models/lstm_model.py`
   - `models/transformer_model.py`
   - `models/hybrid_model.py` (used by both `hybrid_best.pt` and `hybrid_weighted_best.pt`)
3. **Checkpoint files are ignored by Git** via `.gitignore` so large binaries are not accidentally committed.
4. Once both the exact model classes and checkpoint files are in place, reload the **Music Generation** page and each model's status badge will automatically update to **Ready**.
