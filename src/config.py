"""Configuration dataclasses and filesystem paths for CodeAlpha Music Generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    midi_dir: Path = ROOT_DIR / "data" / "midi"
    processed_dir: Path = ROOT_DIR / "data" / "processed"
    models_dir: Path = ROOT_DIR / "models"
    outputs_dir: Path = ROOT_DIR / "outputs"
    static_dir: Path = ROOT_DIR / "static"

    @property
    def tokens_file(self) -> Path:
        return self.processed_dir / "tokens.json"

    @property
    def vocab_file(self) -> Path:
        return self.models_dir / "vocab.json"

    @property
    def checkpoint_file(self) -> Path:
        return self.models_dir / "music_lstm.pt"

    @property
    def metrics_file(self) -> Path:
        return self.models_dir / "training_metrics.json"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.midi_dir,
            self.midi_dir / "classical",
            self.midi_dir / "ragtime_jazz",
            self.midi_dir / "custom",
            self.processed_dir,
            self.models_dir,
            self.outputs_dir,
            self.static_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    seq_length: int = 32
    embedding_dim: int = 96
    hidden_size: int = 192
    num_layers: int = 2
    dropout: float = 0.25
    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 2e-3
    grad_clip: float = 1.0
    val_split: float = 0.1
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GenerateConfig:
    num_tokens: int = 96
    temperature: float = 0.85
    top_k: int = 16
    top_p: float = 0.92
    tempo_bpm: int = 108
    scale: str = "Free"
    loop_resolve: bool = True
    timbre: str = "acoustic_piano"
    seed_notes: str = ""
    seed_piece: str = ""
    random_seed: int | None = None
    title: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
