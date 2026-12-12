"""Export trained PyTorch MusicLSTM weights & metadata for the static GitHub Pages live demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import ProjectPaths


def export_browser_demo_bundle(
    paths: ProjectPaths | None = None,
    docs_dir: Path | None = None,
) -> dict[str, Any]:
    """Quantize trained MusicLSTM weights to int16 binary + JSON manifest for browser inference."""
    paths = paths or ProjectPaths()
    docs_dir = docs_dir or (paths.root / "docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    if not paths.checkpoint_file.exists():
        raise FileNotFoundError("Checkpoint not found. Train the model before exporting.")

    ckpt = torch.load(paths.checkpoint_file, map_location="cpu", weights_only=True)
    state_dict: dict[str, torch.Tensor] = ckpt["model_state_dict"]
    vocab = json.loads(paths.vocab_file.read_text(encoding="utf-8"))
    metrics = (
        json.loads(paths.metrics_file.read_text(encoding="utf-8"))
        if paths.metrics_file.exists()
        else {}
    )
    tokens_data = (
        json.loads(paths.tokens_file.read_text(encoding="utf-8"))
        if paths.tokens_file.exists()
        else {"pieces": [], "stats": {}}
    )

    tensor_manifest: dict[str, dict[str, Any]] = {}
    binary_chunks: list[bytes] = []
    byte_offset = 0

    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0
        scale = max_abs / 32767.0 if max_abs > 1e-8 else 1.0
        quantized = np.clip(np.round(arr / scale), -32767, 32767).astype("<i2")
        raw = quantized.tobytes()

        tensor_manifest[name] = {
            "shape": list(arr.shape),
            "scale": scale,
            "byteOffset": byte_offset,
            "length": int(arr.size),
        }
        binary_chunks.append(raw)
        byte_offset += len(raw)

    weights_bin_path = docs_dir / "model_weights.bin"
    weights_bin_path.write_bytes(b"".join(binary_chunks))

    # Include compact seed motifs from real corpus pieces so browser users can seed by piece
    seed_pieces = [
        {
            "file": p["file"],
            "genre": p.get("genre", "unknown"),
            "key": p.get("key", "Unknown"),
            "seed_indices": [i for i in p.get("indices", [])[:32] if i != 0],
        }
        for p in tokens_data.get("pieces", [])[:40]
        if len([i for i in p.get("indices", [])[:32] if i != 0]) >= 8
    ]

    bundle = {
        "config": ckpt["config"],
        "vocab_size": ckpt["vocab_size"],
        "token_to_idx": vocab["token_to_idx"],
        "idx_to_token": vocab["idx_to_token"],
        "tensors": tensor_manifest,
        "metrics": {
            "architecture": metrics.get("architecture", "MusicLSTM"),
            "parameter_count": metrics.get("parameter_count", 0),
            "best_epoch": metrics.get("best_epoch", 0),
            "best_val_loss": metrics.get("best_val_loss", 0),
            "best_val_perplexity": metrics.get("best_val_perplexity", 0),
            "total_seconds": metrics.get("total_seconds", 0),
            "corpus_stats": metrics.get("corpus_stats", tokens_data.get("stats", {})),
            "history": metrics.get("history", []),
        },
        "seed_pieces": seed_pieces,
    }

    bundle_path = docs_dir / "demo_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    return {
        "weights_bin": str(weights_bin_path),
        "weights_kb": round(weights_bin_path.stat().st_size / 1024, 1),
        "bundle_json": str(bundle_path),
        "bundle_kb": round(bundle_path.stat().st_size / 1024, 1),
    }
