"""Automated tests for preprocessing, LSTM model, WAV synthesizer, and FastAPI studio."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from app import app
from src.generator import _build_scale_mask, _sample_next_token, _token_pitch_classes
from src.model import MusicLSTM
from src.preprocess import extract_tokens_from_midi, quantize_duration, tokens_to_music21_stream
from src.synthesizer import parse_midi_note_events, render_midi_to_wav


def test_quantize_duration() -> None:
    assert quantize_duration(0.1) == 0.25
    assert quantize_duration(0.48) == 0.5
    assert quantize_duration(1.05) == 1.0
    assert quantize_duration(6.0) == 4.0


def test_tokens_midi_roundtrip_and_wav_synthesis(tmp_path: Path) -> None:
    tokens = [
        "N:C4|0.5",
        "N:E4|0.5",
        "C:C4.E4.G4|1",
        "R:0.5",
        "N:G4|0.5",
        "N:C5|1",
    ]
    score = tokens_to_music21_stream(tokens, tempo_bpm=120, instrument_name="acoustic_piano")
    midi_path = tmp_path / "test_piece.mid"
    score.write("midi", fp=str(midi_path))
    assert midi_path.exists()

    extracted = extract_tokens_from_midi(midi_path)
    assert extracted["note_count"] >= 4
    assert extracted["chord_count"] >= 1
    assert len(extracted["tokens"]) >= 5

    wav_path = tmp_path / "test_piece.wav"
    audio_info = render_midi_to_wav(midi_path, wav_path, timbre="electric_piano")
    assert wav_path.exists()
    assert audio_info["duration_sec"] > 1.0
    assert audio_info["note_events"] >= 5

    events, _ = parse_midi_note_events(midi_path)
    assert len(events) >= 5

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        assert np.max(np.abs(frames)) > 1000


def test_scale_mask_and_sampling() -> None:
    idx_to_token = {
        0: "<UNK>",
        1: "N:C4|0.5",
        2: "N:C#4|0.5",
        3: "N:D4|0.5",
        4: "N:E4|0.5",
        5: "N:F4|0.5",
        6: "N:G4|0.5",
        7: "N:A4|0.5",
        8: "N:B4|0.5",
        9: "N:F#4|0.5",
        10: "R:0.5",
        11: "N:C5|0.5",
    }
    mask = _build_scale_mask(idx_to_token, "C Major", vocab_size=len(idx_to_token))
    assert mask is not None
    assert not mask[2]  # C#4 is outside C Major
    assert not mask[9]  # F#4 is outside C Major
    assert mask[1] and mask[4] and mask[10]

    logits = torch.ones(len(idx_to_token))
    for _ in range(25):
        chosen = _sample_next_token(logits, [1], temperature=0.9, top_k=8, top_p=0.95, scale_mask=mask)
        assert chosen != 0
        assert chosen not in (2, 9)
        pcs = _token_pitch_classes(idx_to_token[chosen])
        assert all(pc in {0, 2, 4, 5, 7, 9, 11} for pc in pcs)


def test_lstm_forward_shape() -> None:
    model = MusicLSTM(vocab_size=64, embedding_dim=32, hidden_size=48, num_layers=2, dropout=0.1)
    x = torch.randint(0, 64, (4, 16))
    logits, hidden = model(x)
    assert logits.shape == (4, 16, 64)
    assert len(hidden) == 2


def test_api_status_and_homepage() -> None:
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "CadenceAI" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    body = r_status.json()
    assert "scales" in body
    assert "timbres" in body
    assert "C Major" in body["scales"]


def test_api_generate_and_download() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/generate",
        json={
            "num_tokens": 24,
            "temperature": 0.85,
            "top_k": 12,
            "top_p": 0.92,
            "tempo_bpm": 110,
            "scale": "C Major",
            "loop_resolve": True,
            "timbre": "acoustic_piano",
            "seed_notes": "C4 E4 G4",
            "random_seed": 123,
            "title": "Pytest Smoke Track",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    comp_id = data["id"]
    assert data["note_event_count"] > 0
    assert data["duration_sec"] > 0

    try:
        r_mid = client.get(data["midi_url"])
        assert r_mid.status_code == 200
        assert r_mid.content.startswith(b"MThd")

        r_wav = client.get(data["wav_url"])
        assert r_wav.status_code == 200
        assert r_wav.content.startswith(b"RIFF")
    finally:
        r_del = client.delete(f"/api/compositions/{comp_id}")
        assert r_del.status_code == 200
