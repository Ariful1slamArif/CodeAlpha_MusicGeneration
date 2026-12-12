"""Command-line interface for dataset collection, preprocessing, training, and generation."""

from __future__ import annotations

import argparse
import json

from src.config import GenerateConfig, ProjectPaths, TrainConfig
from src.corpus import collect_midi_corpus, inspect_midi_dataset
from src.export_demo import export_browser_demo_bundle
from src.generator import generate_composition
from src.model import train_music_model
from src.preprocess import preprocess_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="codealpha-music",
        description="CodeAlpha AI Music Generation (LSTM + music21 + Polyphonic WAV Synth)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="Export real public-domain MIDI corpus via music21")
    p_collect.add_argument("--overwrite", action="store_true", help="Re-export existing MIDI files")

    p_prep = sub.add_parser("preprocess", help="Preprocess MIDI files into musical tokens")
    p_prep.add_argument("--min-freq", type=int, default=2, help="Minimum token frequency for vocabulary")

    p_train = sub.add_parser("train", help="Train the PyTorch MusicLSTM model")
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--seq-length", type=int, default=32)
    p_train.add_argument("--hidden-size", type=int, default=192)
    p_train.add_argument("--lr", type=float, default=2e-3)

    p_gen = sub.add_parser("generate", help="Generate MIDI and WAV audio from the trained LSTM")
    p_gen.add_argument("--num-tokens", type=int, default=96)
    p_gen.add_argument("--temperature", type=float, default=0.85)
    p_gen.add_argument("--top-k", type=int, default=16)
    p_gen.add_argument("--top-p", type=float, default=0.92)
    p_gen.add_argument("--tempo", type=int, default=108)
    p_gen.add_argument("--scale", type=str, default="Free")
    p_gen.add_argument("--timbre", type=str, default="acoustic_piano")
    p_gen.add_argument("--seed-notes", type=str, default="")
    p_gen.add_argument("--output-id", type=str, default=None)
    p_gen.add_argument("--title", type=str, default="")

    sub.add_parser("inspect", help="Inspect current MIDI dataset and processed stats")
    sub.add_parser("export-demo", help="Export quantized weights & bundle for GitHub Pages live demo")

    args = parser.parse_args()
    paths = ProjectPaths()

    if args.command == "collect":
        res = collect_midi_corpus(paths=paths, overwrite=args.overwrite)
        print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=2))
    elif args.command == "preprocess":
        res = preprocess_corpus(paths=paths, min_token_freq=args.min_freq)
        print(json.dumps(res["stats"], indent=2))
    elif args.command == "train":
        cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            hidden_size=args.hidden_size,
            learning_rate=args.lr,
        )
        res = train_music_model(
            config=cfg,
            paths=paths,
            progress_callback=lambda rec: print(
                f"Epoch {rec['epoch']:02d}/{cfg.epochs} | "
                f"train_loss={rec['train_loss']:.4f} | val_loss={rec['val_loss']:.4f} | "
                f"ppl={rec['val_perplexity']:.2f} ({rec['seconds']:.2f}s)",
                flush=True,
            ),
        )
        print(f"\nBest epoch: {res['best_epoch']} | Best val_loss: {res['best_val_loss']} | PPL: {res['best_val_perplexity']}")
    elif args.command == "generate":
        cfg = GenerateConfig(
            num_tokens=args.num_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            tempo_bpm=args.tempo,
            scale=args.scale,
            timbre=args.timbre,
            seed_notes=args.seed_notes,
            title=args.title,
        )
        res = generate_composition(config=cfg, paths=paths, output_id=args.output_id)
        print(
            json.dumps(
                {k: v for k, v in res.items() if k not in ("piano_roll", "tokens_preview")},
                indent=2,
            )
        )
    elif args.command == "inspect":
        res = inspect_midi_dataset(paths=paths)
        print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=2))
    elif args.command == "export-demo":
        res = export_browser_demo_bundle(paths=paths)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
