"""Controllable LSTM music sequence generation, MIDI export, and Piano Roll extraction."""

from __future__ import annotations

import json
import random
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from music21 import pitch

from src.config import GenerateConfig, ProjectPaths
from src.model import load_trained_model
from src.preprocess import tokens_to_music21_stream
from src.synthesizer import parse_midi_note_events, render_midi_to_wav

SCALES: dict[str, tuple[set[int], str]] = {
    "Free": (set(range(12)), "C4"),
    "C Major": ({0, 2, 4, 5, 7, 9, 11}, "C4"),
    "A Minor": ({9, 11, 0, 2, 4, 5, 7}, "A4"),
    "G Major": ({7, 9, 11, 0, 2, 4, 6}, "G4"),
    "D Dorian": ({2, 4, 5, 7, 9, 11, 0}, "D4"),
    "F Major": ({5, 7, 9, 10, 0, 2, 4}, "F4"),
    "E Minor": ({4, 6, 7, 9, 11, 0, 2}, "E4"),
    "C Pentatonic": ({0, 2, 4, 7, 9}, "C4"),
    "C Blues": ({0, 3, 5, 6, 7, 10}, "C4"),
}


def _token_pitch_classes(token: str) -> list[int]:
    if token == "<UNK>" or token.startswith("R:"):
        return []
    kind_and_pitch = token.split("|", 1)[0]
    if kind_and_pitch.startswith("N:"):
        p_str = kind_and_pitch[2:].replace("b", "-")
        try:
            return [pitch.Pitch(p_str).pitchClass]
        except Exception:
            return []
    if kind_and_pitch.startswith("C:"):
        pcs: list[int] = []
        for raw in kind_and_pitch[2:].split("."):
            try:
                pcs.append(pitch.Pitch(raw.replace("b", "-")).pitchClass)
            except Exception:
                continue
        return pcs
    return []


def _build_scale_mask(idx_to_token: dict[int, str], scale_name: str, vocab_size: int) -> torch.Tensor | None:
    if scale_name not in SCALES or scale_name == "Free":
        return None
    allowed_pcs, _ = SCALES[scale_name]
    allowed_mask = torch.zeros(vocab_size, dtype=torch.bool)
    allowed_count = 0
    for idx in range(1, vocab_size):
        tok = idx_to_token.get(idx, "<UNK>")
        if tok.startswith("R:"):
            allowed_mask[idx] = True
            continue
        pcs = _token_pitch_classes(tok)
        if pcs and all(pc in allowed_pcs for pc in pcs):
            allowed_mask[idx] = True
            allowed_count += 1
    if allowed_count < 8:
        return None
    return allowed_mask


def _resolve_seed_indices(
    seed_notes: str,
    seed_piece: str,
    token_to_idx: dict[str, int],
    seq_length: int,
    paths: ProjectPaths,
    rng: random.Random,
) -> tuple[list[int], str]:
    """Build initial token index sequence from user notes, a corpus piece, or a random piece."""
    # 1. User-provided custom motif notes (e.g. "C4 E4 G4" or "N:C4|0.5 N:E4|0.5")
    if seed_notes.strip():
        matched: list[int] = []
        for raw in seed_notes.replace(",", " ").split():
            item = raw.strip()
            if not item:
                continue
            if item in token_to_idx:
                matched.append(token_to_idx[item])
                continue
            # Try exact N:<item>|... prefix match
            normalized = item.replace("-", "b")
            candidates = [
                idx
                for tok, idx in token_to_idx.items()
                if tok.startswith(f"N:{normalized}|") or tok.startswith(f"N:{normalized.upper()}|")
            ]
            if candidates:
                matched.append(candidates[0])
        if matched:
            return matched[-seq_length:], f"Custom motif ({len(matched)} tokens)"

    # 2. Corpus piece seed from tokens.json
    if paths.tokens_file.exists():
        data = json.loads(paths.tokens_file.read_text(encoding="utf-8"))
        pieces = data.get("pieces", [])
        chosen = None
        if seed_piece:
            for p in pieces:
                if p["file"] == seed_piece:
                    chosen = p
                    break
        if chosen is None and pieces:
            chosen = rng.choice(pieces)
        if chosen and chosen.get("indices"):
            seq = [i for i in chosen["indices"] if i != 0]
            if len(seq) >= 8:
                max_start = max(0, len(seq) - min(seq_length, len(seq)))
                start = rng.randint(0, max_start) if max_start > 0 else 0
                take = min(seq_length, len(seq) - start)
                return seq[start : start + take], f"Corpus seed: {chosen['file']}"

    # 3. Fallback: pick non-UNK tokens from vocabulary
    valid_ids = [idx for tok, idx in token_to_idx.items() if idx != 0 and not tok.startswith("R:")]
    sample = rng.choices(valid_ids, k=min(8, len(valid_ids)))
    return sample, "Vocabulary seed"


def _sample_next_token(
    logits: torch.Tensor,
    recent_tokens: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    scale_mask: torch.Tensor | None,
) -> int:
    logits = logits.clone()
    logits[0] = float("-inf")  # Never emit <UNK>

    # Gentle repetition penalty on recent 4 tokens
    for prev_idx in recent_tokens[-4:]:
        if prev_idx > 0:
            if logits[prev_idx] > 0:
                logits[prev_idx] /= 1.18
            else:
                logits[prev_idx] *= 1.18

    if scale_mask is not None:
        logits[~scale_mask] = float("-inf")

    temp = max(0.2, min(2.0, float(temperature)))
    logits = logits / temp

    # Top-K filtering
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        top_vals, _ = torch.topk(logits, k)
        threshold = top_vals[-1]
        logits[logits < threshold] = float("-inf")

    # Top-P (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[1:] = sorted_remove[:-1].clone()
        sorted_remove[0] = False
        indices_to_remove = sorted_indices[sorted_remove]
        logits[indices_to_remove] = float("-inf")

    probs = torch.softmax(logits, dim=-1)
    if torch.isnan(probs).any() or float(probs.sum()) <= 0.0:
        # Safe fallback to highest-logit valid token
        valid = torch.where(torch.isfinite(logits))[0]
        return int(valid[0].item()) if len(valid) > 0 else 1

    next_idx = int(torch.multinomial(probs, num_samples=1).item())
    return next_idx


def generate_composition(
    config: GenerateConfig | None = None,
    paths: ProjectPaths | None = None,
    output_id: str | None = None,
) -> dict[str, Any]:
    """Generate a new musical sequence, save MIDI + WAV + metadata JSON."""
    config = config or GenerateConfig()
    paths = paths or ProjectPaths()
    paths.ensure_dirs()

    seed_val = config.random_seed if config.random_seed is not None else random.randint(1, 999999)
    rng = random.Random(seed_val)
    torch.manual_seed(seed_val)
    np.random.seed(seed_val)

    model, token_to_idx, idx_to_token, ckpt = load_trained_model(paths=paths, device="cpu")
    seq_length = int(ckpt["config"]["seq_length"])
    vocab_size = int(ckpt["vocab_size"])

    seed_indices, seed_label = _resolve_seed_indices(
        seed_notes=config.seed_notes,
        seed_piece=config.seed_piece,
        token_to_idx=token_to_idx,
        seq_length=seq_length,
        paths=paths,
        rng=rng,
    )

    scale_mask = _build_scale_mask(idx_to_token, config.scale, vocab_size)
    generated_indices = list(seed_indices)

    with torch.no_grad():
        for _ in range(config.num_tokens):
            context = generated_indices[-seq_length:]
            x = torch.tensor([context], dtype=torch.long)
            logits, _ = model(x)
            next_logits = logits[0, -1, :]
            next_idx = _sample_next_token(
                logits=next_logits,
                recent_tokens=generated_indices,
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p,
                scale_mask=scale_mask,
            )
            generated_indices.append(next_idx)

    # Slice off the corpus seed prefix if user didn't pass custom notes, or keep full flow
    new_indices = generated_indices[len(seed_indices) :]
    if config.seed_notes.strip():
        output_indices = seed_indices + new_indices
    else:
        output_indices = new_indices

    tokens = [idx_to_token.get(idx, "<UNK>") for idx in output_indices if idx != 0]

    # Optional loop-ready tonic cadence resolution
    if config.loop_resolve and tokens:
        root_note = SCALES.get(config.scale, (set(), "C4"))[1]
        cadence_tok = f"N:{root_note}|2"
        if tokens[-1] != cadence_tok:
            tokens.append(cadence_tok)

    score = tokens_to_music21_stream(
        tokens,
        tempo_bpm=config.tempo_bpm,
        instrument_name=config.timbre,
    )

    try:
        detected_key = str(score.analyze("key"))
    except Exception:
        detected_key = config.scale if config.scale != "Free" else "C major"

    comp_id = output_id or f"gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
    midi_path = paths.outputs_dir / f"{comp_id}.mid"
    wav_path = paths.outputs_dir / f"{comp_id}.wav"
    meta_path = paths.outputs_dir / f"{comp_id}.json"

    score.write("midi", fp=str(midi_path))
    audio_info = render_midi_to_wav(midi_path, wav_path, timbre=config.timbre)

    # Extract piano roll notes directly from the saved MIDI so timing matches audio 1:1
    note_events, total_sec = parse_midi_note_events(midi_path)
    piano_roll = [
        {
            "pitch": ev.pitch,
            "name": pitch.Pitch(ev.pitch).nameWithOctave.replace("-", "b"),
            "start": round(ev.start_sec, 4),
            "end": round(ev.end_sec, 4),
            "duration": round(ev.end_sec - ev.start_sec, 4),
            "velocity": ev.velocity,
        }
        for ev in note_events
    ]

    pitches = [ev.pitch for ev in note_events]
    pitch_range = (
        f"{pitch.Pitch(min(pitches)).nameWithOctave} - {pitch.Pitch(max(pitches)).nameWithOctave}"
        if pitches
        else "N/A"
    )

    title = config.title.strip() or f"{config.scale} {config.timbre.replace('_', ' ').title()}"
    result = {
        "id": comp_id,
        "title": title,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed_source": seed_label,
        "random_seed": seed_val,
        "detected_key": detected_key,
        "pitch_range": pitch_range,
        "token_count": len(tokens),
        "note_event_count": len(piano_roll),
        "duration_sec": audio_info["duration_sec"],
        "midi_duration_sec": round(total_sec, 2),
        "midi_url": f"/api/outputs/{comp_id}.mid",
        "wav_url": f"/api/outputs/{comp_id}.wav",
        "midi_file": str(midi_path.relative_to(paths.root)).replace("\\", "/"),
        "wav_file": str(wav_path.relative_to(paths.root)).replace("\\", "/"),
        "config": config.to_dict(),
        "tokens_preview": tokens[:64],
        "piano_roll": piano_roll,
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def list_generated_compositions(paths: ProjectPaths | None = None) -> list[dict[str, Any]]:
    """Return metadata summaries of saved compositions sorted newest-first."""
    paths = paths or ProjectPaths()
    if not paths.outputs_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for meta_file in sorted(paths.outputs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            items.append(
                {
                    "id": data["id"],
                    "title": data.get("title", data["id"]),
                    "created_at": data.get("created_at", ""),
                    "detected_key": data.get("detected_key", "Unknown"),
                    "duration_sec": data.get("duration_sec", 0),
                    "note_event_count": data.get("note_event_count", 0),
                    "tempo_bpm": data.get("config", {}).get("tempo_bpm", 108),
                    "scale": data.get("config", {}).get("scale", "Free"),
                    "timbre": data.get("config", {}).get("timbre", "acoustic_piano"),
                    "midi_url": data.get("midi_url", f"/api/outputs/{data['id']}.mid"),
                    "wav_url": data.get("wav_url", f"/api/outputs/{data['id']}.wav"),
                }
            )
        except Exception:
            continue
    return items
