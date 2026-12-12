"""MIDI preprocessing and musical tokenization using music21."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from music21 import chord, converter, note, stream

from src.config import ProjectPaths
from src.corpus import list_midi_files

logger = logging.getLogger(__name__)

# Standard rhythmic grid in quarter-note beats
QUANTIZE_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def quantize_duration(quarter_length: float) -> float:
    """Snap a music21 quarterLength duration to the nearest musical grid step."""
    ql = max(0.25, min(4.0, float(quarter_length)))
    return min(QUANTIZE_GRID, key=lambda g: abs(g - ql))


def _format_duration(dur: float) -> str:
    return f"{dur:g}"


def _clamp_midi_pitch(midi_val: int) -> bool:
    return 24 <= midi_val <= 96


def extract_tokens_from_midi(midi_path: Path, max_chord_notes: int = 3) -> dict[str, Any]:
    """Parse a MIDI file into ordered pitch+duration tokens using music21."""
    score = converter.parse(str(midi_path))

    # Flatten parts or chordify polyphonic streams cleanly by offset
    try:
        detected_key = str(score.analyze("key"))
    except Exception:
        detected_key = "Unknown"

    flat = score.flatten().notesAndRests
    tokens: list[str] = []
    pitch_counter: Counter[str] = Counter()
    note_count = 0
    chord_count = 0
    rest_count = 0

    for element in flat:
        dur = quantize_duration(element.quarterLength)
        dur_str = _format_duration(dur)

        if isinstance(element, note.Note):
            if not _clamp_midi_pitch(element.pitch.midi):
                continue
            pname = element.pitch.nameWithOctave.replace("-", "b")
            tokens.append(f"N:{pname}|{dur_str}")
            pitch_counter[element.pitch.name.replace("-", "b")] += 1
            note_count += 1

        elif isinstance(element, chord.Chord):
            valid_pitches = sorted(
                {p for p in element.pitches if _clamp_midi_pitch(p.midi)},
                key=lambda p: p.midi,
            )
            if not valid_pitches:
                continue
            # Keep outer voices + middle voice to prevent vocabulary explosion
            if len(valid_pitches) > max_chord_notes:
                valid_pitches = [
                    valid_pitches[0],
                    valid_pitches[len(valid_pitches) // 2],
                    valid_pitches[-1],
                ]
            if len(valid_pitches) == 1:
                pname = valid_pitches[0].nameWithOctave.replace("-", "b")
                tokens.append(f"N:{pname}|{dur_str}")
                pitch_counter[valid_pitches[0].name.replace("-", "b")] += 1
                note_count += 1
            else:
                names = ".".join(p.nameWithOctave.replace("-", "b") for p in valid_pitches)
                tokens.append(f"C:{names}|{dur_str}")
                for p in valid_pitches:
                    pitch_counter[p.name.replace("-", "b")] += 1
                chord_count += 1

        elif isinstance(element, note.Rest):
            # Avoid long consecutive rests
            if tokens and tokens[-1].startswith("R:"):
                continue
            tokens.append(f"R:{dur_str}")
            rest_count += 1

    return {
        "file": midi_path.name,
        "key": detected_key,
        "tokens": tokens,
        "note_count": note_count,
        "chord_count": chord_count,
        "rest_count": rest_count,
        "pitch_counts": dict(pitch_counter),
    }


def preprocess_corpus(
    paths: ProjectPaths | None = None,
    min_token_freq: int = 2,
    min_piece_tokens: int = 24,
) -> dict[str, Any]:
    """Preprocess all MIDI files in data/midi into indexed sequences and vocabulary."""
    paths = paths or ProjectPaths()
    paths.ensure_dirs()
    midi_files = list_midi_files(paths)
    if not midi_files:
        raise FileNotFoundError(
            f"No MIDI files found in {paths.midi_dir}. Run corpus collection first."
        )

    pieces: list[dict[str, Any]] = []
    global_token_freq: Counter[str] = Counter()
    global_pitch_freq: Counter[str] = Counter()
    key_freq: Counter[str] = Counter()

    for midi_path in midi_files:
        try:
            extracted = extract_tokens_from_midi(midi_path)
            if len(extracted["tokens"]) < min_piece_tokens:
                logger.info("Skipping short MIDI %s (%d tokens)", midi_path.name, len(extracted["tokens"]))
                continue
            rel = str(midi_path.relative_to(paths.midi_dir)).replace("\\", "/")
            genre = rel.split("/")[0] if "/" in rel else "root"
            extracted["genre"] = genre
            extracted["relative_path"] = rel
            pieces.append(extracted)
            global_token_freq.update(extracted["tokens"])
            global_pitch_freq.update(extracted["pitch_counts"])
            key_freq[extracted["key"]] += 1
        except Exception as exc:
            logger.warning("Failed preprocessing %s: %s", midi_path.name, exc)

    if not pieces:
        raise RuntimeError("No valid MIDI sequences could be extracted.")

    # Build vocabulary keeping tokens with frequency >= min_token_freq (fallback to all if small)
    filtered_tokens = sorted(
        tok for tok, cnt in global_token_freq.items() if cnt >= min_token_freq
    )
    if len(filtered_tokens) < 32:
        filtered_tokens = sorted(global_token_freq.keys())

    vocab_list = ["<UNK>"] + filtered_tokens
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab_list)}
    idx_to_token = {str(idx): tok for idx, tok in enumerate(vocab_list)}

    encoded_pieces: list[dict[str, Any]] = []
    total_tokens = 0
    unk_tokens = 0

    for piece in pieces:
        indices = [token_to_idx.get(t, 0) for t in piece["tokens"]]
        total_tokens += len(indices)
        unk_tokens += sum(1 for i in indices if i == 0)
        encoded_pieces.append(
            {
                "file": piece["file"],
                "genre": piece["genre"],
                "key": piece["key"],
                "length": len(indices),
                "indices": indices,
                "seed_preview": piece["tokens"][:16],
            }
        )

    stats = {
        "num_pieces": len(encoded_pieces),
        "total_tokens": total_tokens,
        "vocab_size": len(vocab_list),
        "unk_ratio": round(unk_tokens / max(1, total_tokens), 4),
        "note_events": sum(p["note_count"] for p in pieces),
        "chord_events": sum(p["chord_count"] for p in pieces),
        "rest_events": sum(p["rest_count"] for p in pieces),
        "top_keys": dict(key_freq.most_common(8)),
        "pitch_histogram": dict(global_pitch_freq.most_common(12)),
    }

    payload = {
        "stats": stats,
        "token_to_idx": token_to_idx,
        "idx_to_token": idx_to_token,
        "pieces": encoded_pieces,
    }
    paths.tokens_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    vocab_payload = {
        "vocab_size": len(vocab_list),
        "token_to_idx": token_to_idx,
        "idx_to_token": idx_to_token,
    }
    paths.vocab_file.write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")
    return payload


def tokens_to_music21_stream(
    tokens: list[str],
    tempo_bpm: int = 108,
    instrument_name: str = "Piano",
) -> stream.Score:
    """Convert generated tokens back into a playable music21 Score."""
    from music21 import instrument, tempo

    score = stream.Score()
    part = stream.Part()
    part.insert(0, tempo.MetronomeMark(number=tempo_bpm))

    inst_map = {
        "acoustic_piano": instrument.Piano(),
        "electric_piano": instrument.ElectricPiano(),
        "pluck_harp": instrument.Harp(),
        "warm_pad": instrument.StringInstrument(),
    }
    part.insert(0, inst_map.get(instrument_name, instrument.Piano()))

    current_offset = 0.0
    for tok in tokens:
        if tok == "<UNK>":
            continue
        try:
            kind_and_pitch, dur_str = tok.split("|", 1)
            dur = float(dur_str)
        except ValueError:
            # Handle Rest token R:<dur>
            if tok.startswith("R:"):
                try:
                    dur = float(tok.split(":", 1)[1])
                    r = note.Rest(quarterLength=dur)
                    part.insert(current_offset, r)
                    current_offset += dur
                except ValueError:
                    continue
            continue

        if kind_and_pitch.startswith("N:"):
            pitch_str = kind_and_pitch[2:].replace("b", "-")
            n = note.Note(pitch_str, quarterLength=dur)
            n.volume.velocity = 84
            part.insert(current_offset, n)
            current_offset += dur
        elif kind_and_pitch.startswith("C:"):
            chord_pitches = [p.replace("b", "-") for p in kind_and_pitch[2:].split(".")]
            c = chord.Chord(chord_pitches, quarterLength=dur)
            c.volume.velocity = 78
            part.insert(current_offset, c)
            current_offset += dur

    score.insert(0, part)
    return score
