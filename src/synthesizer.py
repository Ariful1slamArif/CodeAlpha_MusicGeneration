"""Polyphonic MIDI-to-WAV audio synthesizer in pure Python/NumPy."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import mido
import numpy as np


SAMPLE_RATE = 44100


@dataclass
class NoteEvent:
    pitch: int
    start_sec: float
    end_sec: float
    velocity: int


def parse_midi_note_events(midi_path: Path) -> tuple[list[NoteEvent], float]:
    """Parse a MIDI file into absolute-time NoteEvent intervals using mido."""
    mid = mido.MidiFile(str(midi_path))
    ticks_per_beat = mid.ticks_per_beat or 480

    # Collect all messages across tracks converted to absolute ticks, handling tempo changes
    merged = mido.merge_tracks(mid.tracks)
    tempo_us = 500000  # default 120 BPM
    current_sec = 0.0
    active: dict[tuple[int, int], list[tuple[float, int]]] = {}
    events: list[NoteEvent] = []

    for msg in merged:
        if msg.time > 0:
            current_sec += mido.tick2second(msg.time, ticks_per_beat, tempo_us)

        if msg.type == "set_tempo":
            tempo_us = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (getattr(msg, "channel", 0), msg.note)
            active.setdefault(key, []).append((current_sec, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (getattr(msg, "channel", 0), msg.note)
            stack = active.get(key)
            if stack:
                start_sec, vel = stack.pop(0)
                end_sec = max(start_sec + 0.05, current_sec)
                events.append(
                    NoteEvent(
                        pitch=msg.note,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        velocity=vel,
                    )
                )

    # Close any hanging notes
    for (_, pitch), stack in active.items():
        for start_sec, vel in stack:
            events.append(
                NoteEvent(
                    pitch=pitch,
                    start_sec=start_sec,
                    end_sec=max(start_sec + 0.35, current_sec),
                    velocity=vel,
                )
            )

    total_sec = max((e.end_sec for e in events), default=1.0)
    return events, total_sec


def _midi_to_freq(midi_pitch: int) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


def _synthesize_note_waveform(
    freq: float,
    duration_sec: float,
    velocity: int,
    timbre: str,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a single expressive mono note waveform with ADSR & harmonics."""
    release_tail = 0.25 if timbre != "warm_pad" else 0.45
    total_dur = duration_sec + release_tail
    n_samples = max(1, int(total_dur * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    note_samples = max(1, int(duration_sec * sample_rate))

    amp = (velocity / 127.0) ** 1.25

    if timbre == "electric_piano":
        # Warm Rhodes-style tine + fundamental + gentle tremolo
        wave_sig = (
            1.00 * np.sin(2.0 * np.pi * freq * t)
            + 0.38 * np.sin(2.0 * np.pi * (2.0 * freq) * t) * np.exp(-3.2 * t)
            + 0.16 * np.sin(2.0 * np.pi * (3.0 * freq) * t) * np.exp(-6.0 * t)
            + 0.08 * np.sin(2.0 * np.pi * (7.0 * freq) * t) * np.exp(-16.0 * t)
        )
        tremolo = 1.0 - 0.12 * np.sin(2.0 * np.pi * 4.5 * t)
        decay = np.exp(-1.5 * t)
        attack_sec = 0.008
        sig = wave_sig * tremolo * decay

    elif timbre == "pluck_harp":
        # Bright plucked string harmonics with fast upper harmonic damping
        wave_sig = (
            0.85 * np.sin(2.0 * np.pi * freq * t)
            + 0.50 * np.sin(2.0 * np.pi * (2.0 * freq) * t) * np.exp(-4.5 * t)
            + 0.30 * np.sin(2.0 * np.pi * (3.0 * freq) * t) * np.exp(-7.5 * t)
            + 0.18 * np.sin(2.0 * np.pi * (4.0 * freq) * t) * np.exp(-11.0 * t)
            + 0.10 * np.sin(2.0 * np.pi * (5.0 * freq) * t) * np.exp(-15.0 * t)
        )
        decay = np.exp(-2.6 * t)
        attack_sec = 0.003
        sig = wave_sig * decay

    elif timbre == "warm_pad":
        # Detuned dual-oscillator soft pad
        detune = 1.0035
        wave_sig = (
            0.55 * np.sin(2.0 * np.pi * freq * t)
            + 0.45 * np.sin(2.0 * np.pi * (freq * detune) * t)
            + 0.22 * np.sin(2.0 * np.pi * (2.0 * freq) * t)
            + 0.08 * np.sin(2.0 * np.pi * (3.0 * freq) * t)
        )
        decay = np.exp(-0.4 * t)
        attack_sec = min(0.14, duration_sec * 0.35)
        sig = wave_sig * decay

    else:
        # Default: acoustic_piano with hammer transient and natural string decay
        brightness = min(1.0, max(0.35, 1.2 - (freq / 1600.0)))
        wave_sig = (
            1.00 * np.sin(2.0 * np.pi * freq * t)
            + 0.45 * brightness * np.sin(2.0 * np.pi * (2.0 * freq * 1.0003) * t) * np.exp(-2.0 * t)
            + 0.24 * brightness * np.sin(2.0 * np.pi * (3.0 * freq * 1.0008) * t) * np.exp(-3.8 * t)
            + 0.12 * brightness * np.sin(2.0 * np.pi * (4.0 * freq * 1.0015) * t) * np.exp(-6.0 * t)
            + 0.06 * brightness * np.sin(2.0 * np.pi * (5.0 * freq) * t) * np.exp(-9.0 * t)
        )
        decay = np.exp(-1.9 * t)
        attack_sec = 0.005
        sig = wave_sig * decay

    # Envelope: smooth attack + sustain + release tail after note_off
    env = np.ones(n_samples, dtype=np.float32)
    attack_samples = max(1, int(attack_sec * sample_rate))
    attack_len = min(attack_samples, n_samples)
    env[:attack_len] = np.linspace(0.0, 1.0, attack_len, dtype=np.float32)

    if note_samples < n_samples:
        rel_len = n_samples - note_samples
        env[note_samples:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32) ** 1.6

    return (sig * env * amp).astype(np.float32)


def render_midi_to_wav(
    midi_path: Path,
    wav_path: Path,
    timbre: str = "acoustic_piano",
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float | int]:
    """Synthesize a MIDI file into a stereo 16-bit PCM WAV file."""
    events, total_sec = parse_midi_note_events(midi_path)
    out_dur = total_sec + 0.75
    total_samples = max(sample_rate, int(math.ceil(out_dur * sample_rate)))

    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    for ev in events:
        freq = _midi_to_freq(ev.pitch)
        dur = max(0.06, ev.end_sec - ev.start_sec)
        mono = _synthesize_note_waveform(freq, dur, ev.velocity, timbre=timbre, sample_rate=sample_rate)

        start_idx = max(0, int(ev.start_sec * sample_rate))
        end_idx = min(total_samples, start_idx + len(mono))
        usable = end_idx - start_idx
        if usable <= 0:
            continue

        # Subtle stereo spread based on MIDI pitch (lower notes slightly left, higher slightly right)
        pan = float(np.clip((ev.pitch - 60) / 36.0, -0.45, 0.45))
        left_gain = math.sqrt(0.5 * (1.0 - pan))
        right_gain = math.sqrt(0.5 * (1.0 + pan))

        chunk = mono[:usable]
        stereo[start_idx:end_idx, 0] += chunk * left_gain
        stereo[start_idx:end_idx, 1] += chunk * right_gain

    # Add subtle room ambiance (short stereo feedback delay) for natural polish
    delay_samples = int(0.029 * sample_rate)
    if total_samples > delay_samples + 100:
        wet = np.zeros_like(stereo)
        wet[delay_samples:, 0] = stereo[:-delay_samples, 1] * 0.14
        wet[delay_samples:, 1] = stereo[:-delay_samples, 0] * 0.14
        stereo = stereo + wet

    # Soft limiting + peak normalization to -1 dBFS
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / max(peak, 1.0)
        stereo = np.tanh(stereo * 1.15)
        norm_peak = float(np.max(np.abs(stereo)))
        if norm_peak > 1e-6:
            stereo = stereo * (0.89 / norm_peak)

    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return {
        "duration_sec": round(total_samples / sample_rate, 2),
        "sample_rate": sample_rate,
        "note_events": len(events),
    }
