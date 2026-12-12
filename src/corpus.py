"""MIDI corpus collection and dataset inspection utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from music21 import converter, corpus

from src.config import ProjectPaths

logger = logging.getLogger(__name__)

DEFAULT_CORPUS_SPEC: dict[str, list[tuple[str, int]]] = {
    "classical": [
        ("bach", 22),
        ("mozart", 4),
        ("beethoven", 4),
        ("chopin", 3),
    ],
    "ragtime_jazz": [
        ("joplin", 10),
    ],
}


def _safe_stem(raw_path: str | Path) -> str:
    stem = Path(raw_path).stem
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)


def collect_midi_corpus(
    paths: ProjectPaths | None = None,
    spec: dict[str, list[tuple[str, int]]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export real public-domain scores from music21's corpus into standard MIDI files."""
    paths = paths or ProjectPaths()
    paths.ensure_dirs()
    spec = spec or DEFAULT_CORPUS_SPEC

    manifest: list[dict[str, Any]] = []
    exported_count = 0
    skipped_count = 0
    errors: list[str] = []

    for genre, composers in spec.items():
        genre_dir = paths.midi_dir / genre
        genre_dir.mkdir(parents=True, exist_ok=True)

        for composer_name, limit in composers:
            try:
                composer_files = list(corpus.getComposer(composer_name))
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(f"Failed listing composer {composer_name}: {exc}")
                continue

            selected = composer_files[:limit]
            for item in selected:
                item_str = str(item)
                out_name = f"{composer_name}_{_safe_stem(item_str)}.mid"
                out_path = genre_dir / out_name

                if out_path.exists() and not overwrite:
                    skipped_count += 1
                    manifest.append(
                        {
                            "file": str(out_path.relative_to(paths.root)).replace("\\", "/"),
                            "genre": genre,
                            "composer": composer_name.title(),
                            "source": Path(item_str).name,
                            "status": "existing",
                        }
                    )
                    continue

                try:
                    score = corpus.parse(item)
                    score.write("midi", fp=str(out_path))
                    exported_count += 1
                    manifest.append(
                        {
                            "file": str(out_path.relative_to(paths.root)).replace("\\", "/"),
                            "genre": genre,
                            "composer": composer_name.title(),
                            "source": Path(item_str).name,
                            "status": "exported",
                        }
                    )
                except Exception as exc:
                    msg = f"Failed converting {item_str}: {exc}"
                    logger.warning(msg)
                    errors.append(msg)

    # Also include any custom user MIDI files already in data/midi/custom
    custom_dir = paths.midi_dir / "custom"
    if custom_dir.exists():
        for mid in sorted(custom_dir.glob("*.mid*")):
            manifest.append(
                {
                    "file": str(mid.relative_to(paths.root)).replace("\\", "/"),
                    "genre": "custom",
                    "composer": "User Upload",
                    "source": mid.name,
                    "status": "custom",
                }
            )

    summary = {
        "total_files": len(manifest),
        "exported": exported_count,
        "skipped": skipped_count,
        "errors": errors,
        "files": manifest,
    }
    manifest_path = paths.midi_dir / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def list_midi_files(paths: ProjectPaths | None = None) -> list[Path]:
    """Return all .mid and .midi files under data/midi sorted deterministically."""
    paths = paths or ProjectPaths()
    if not paths.midi_dir.exists():
        return []
    files = [
        p
        for p in paths.midi_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".mid", ".midi")
    ]
    return sorted(files)


def inspect_midi_dataset(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Return dataset summary statistics from disk and processed tokens if available."""
    paths = paths or ProjectPaths()
    midi_files = list_midi_files(paths)

    by_genre: dict[str, int] = {}
    file_entries: list[dict[str, Any]] = []
    for f in midi_files:
        rel = f.relative_to(paths.midi_dir)
        genre = rel.parts[0] if len(rel.parts) > 1 else "root"
        by_genre[genre] = by_genre.get(genre, 0) + 1
        file_entries.append(
            {
                "name": f.name,
                "genre": genre,
                "path": str(f.relative_to(paths.root)).replace("\\", "/"),
                "size_kb": round(f.stat().st_size / 1024, 1),
            }
        )

    processed_stats: dict[str, Any] = {}
    if paths.tokens_file.exists():
        data = json.loads(paths.tokens_file.read_text(encoding="utf-8"))
        processed_stats = data.get("stats", {})

    return {
        "total_midi_files": len(midi_files),
        "genres": by_genre,
        "files": file_entries,
        "processed_stats": processed_stats,
    }


def validate_midi_file(file_path: Path) -> bool:
    """Quickly verify a file can be parsed by music21 as a valid MIDI score."""
    try:
        parsed = converter.parse(str(file_path))
        return len(parsed.recurse().notes) > 0
    except Exception:
        return False
