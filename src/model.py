"""PyTorch LSTM sequence model and training pipeline for MIDI music generation."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import ProjectPaths, TrainConfig


class MusicLSTM(nn.Module):
    """Stacked LSTM language model over quantized musical pitch-duration tokens."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 96,
        hidden_size: int = 192,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.emb_dropout = nn.Dropout(dropout * 0.5)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        emb = self.emb_dropout(self.embedding(x))
        out, hidden = self.lstm(emb, hidden)
        out = self.head_dropout(self.norm(out))
        logits = self.fc(out)
        return logits, hidden


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_training_windows(
    pieces: list[dict[str, Any]],
    seq_length: int,
    stride: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create overlapping next-token sequence windows (X, Y) from encoded pieces."""
    inputs: list[list[int]] = []
    targets: list[list[int]] = []

    for piece in pieces:
        seq = piece["indices"]
        if len(seq) <= seq_length:
            continue
        for start in range(0, len(seq) - seq_length, stride):
            window = seq[start : start + seq_length + 1]
            inputs.append(window[:-1])
            targets.append(window[1:])

    if not inputs:
        raise ValueError(
            f"Dataset sequences are too short for seq_length={seq_length}. "
            "Add more MIDI files or lower seq_length."
        )

    x_tensor = torch.tensor(inputs, dtype=torch.long)
    y_tensor = torch.tensor(targets, dtype=torch.long)
    return x_tensor, y_tensor


def train_music_model(
    config: TrainConfig | None = None,
    paths: ProjectPaths | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train the MusicLSTM model on preprocessed MIDI sequences and save checkpoint."""
    config = config or TrainConfig()
    paths = paths or ProjectPaths()
    paths.ensure_dirs()

    if not paths.tokens_file.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at {paths.tokens_file}. Run preprocessing first."
        )

    _set_seed(config.seed)
    payload = json.loads(paths.tokens_file.read_text(encoding="utf-8"))
    pieces = payload["pieces"]
    vocab_size = payload["stats"]["vocab_size"]

    x_all, y_all = build_training_windows(pieces, seq_length=config.seq_length, stride=2)
    total_windows = len(x_all)

    # Deterministic shuffle before train/val split
    perm = torch.randperm(total_windows)
    x_all = x_all[perm]
    y_all = y_all[perm]

    val_size = max(1, int(total_windows * config.val_split))
    train_size = total_windows - val_size
    if train_size < 1:
        raise ValueError("Not enough training windows after validation split.")

    x_train, y_train = x_all[:train_size], y_all[:train_size]
    x_val, y_val = x_all[train_size:], y_all[train_size:]

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=min(config.batch_size, train_size),
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=min(config.batch_size, val_size),
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MusicLSTM(
        vocab_size=vocab_size,
        embedding_dim=config.embedding_dim,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    # Ignore <UNK> token (index 0) in loss if needed, or keep gentle label smoothing
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs), eta_min=config.learning_rate * 0.1
    )

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 1
    t_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits.reshape(-1, vocab_size), by.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss_sum / max(1, train_batches)

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits, _ = model(bx)
                loss = criterion(logits.reshape(-1, vocab_size), by.reshape(-1))
                val_loss_sum += float(loss.item())
                val_batches += 1

        avg_val_loss = val_loss_sum / max(1, val_batches)
        perplexity = float(np.exp(min(20.0, avg_val_loss)))
        ep_time = round(time.perf_counter() - ep_start, 2)

        record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_perplexity": round(perplexity, 2),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "seconds": ep_time,
        }
        history.append(record)

        if avg_val_loss <= best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": vocab_size,
                    "config": config.to_dict(),
                    "best_val_loss": round(best_val_loss, 4),
                    "best_epoch": best_epoch,
                },
                paths.checkpoint_file,
            )

        if progress_callback:
            progress_callback(record)

    total_seconds = round(time.perf_counter() - t_start, 2)
    param_count = sum(p.numel() for p in model.parameters())

    metrics = {
        "architecture": "MusicLSTM (Embedding + 2-Layer LSTM + LayerNorm + Linear)",
        "device": str(device),
        "parameter_count": param_count,
        "vocab_size": vocab_size,
        "total_windows": total_windows,
        "train_windows": train_size,
        "val_windows": val_size,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_perplexity": round(float(np.exp(min(20.0, best_val_loss))), 2),
        "total_seconds": total_seconds,
        "config": config.to_dict(),
        "corpus_stats": payload["stats"],
        "history": history,
    }
    paths.metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_trained_model(
    paths: ProjectPaths | None = None,
    device: str = "cpu",
) -> tuple[MusicLSTM, dict[str, int], dict[int, str], dict[str, Any]]:
    """Load the saved MusicLSTM checkpoint and token vocabulary."""
    paths = paths or ProjectPaths()
    if not paths.checkpoint_file.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found at {paths.checkpoint_file}. Train the model first."
        )
    if not paths.vocab_file.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found at {paths.vocab_file}. Run preprocessing first."
        )

    vocab_data = json.loads(paths.vocab_file.read_text(encoding="utf-8"))
    token_to_idx: dict[str, int] = vocab_data["token_to_idx"]
    idx_to_token: dict[int, str] = {int(k): v for k, v in vocab_data["idx_to_token"].items()}

    ckpt = torch.load(paths.checkpoint_file, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = MusicLSTM(
        vocab_size=ckpt["vocab_size"],
        embedding_dim=cfg["embedding_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, token_to_idx, idx_to_token, ckpt
