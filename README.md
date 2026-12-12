# CodeAlpha_MusicGeneration — CadenceAI: Neural MIDI & Audio Studio

An end-to-end **AI Music Generation** application built for **CodeAlpha Artificial Intelligence Internship (Task 3)**.

**Live Demo (In-Browser Neural Inference):** https://ariful1slamarif.github.io/CodeAlpha_MusicGeneration/

> The GitHub Pages live demo executes the quantized **PyTorch-trained `MusicLSTM`** weights (`docs/model_weights.bin`, 1.35 MB) directly in your browser, visualizes the generated notes on a playhead-synced Piano Roll, synthesizes stereo PCM `.wav` audio, and builds downloadable Standard MIDI (`.mid`) files with zero backend setup.

## Observed Dataset & Training Results
- **Corpus:** 28 public-domain MIDI scores exported via `music21` (J.S. Bach, W.A. Mozart, L. van Beethoven, F. Chopin, Scott Joplin)
- **Tokenization:** 31,824 musical events (`27,964` notes, `1,438` chords, `2,422` rests), `602` unique pitch-duration tokens (`0.25%` `<UNK>` rate)
- **Model:** `MusicLSTM` (`693,530` parameters — Embedding `96`, 2-layer LSTM `192`, LayerNorm, Linear head)
- **Training (30 epochs, CPU):** Validation loss dropped from `3.2750` (Epoch 1, PPL `26.44`) to **`1.0250`** (Epoch 30, PPL **`2.79`**)

## What Real Problem Does This Solve?
Indie creators, game developers, podcasters, and music students often need **royalty-free background loops, harmonic motifs, and editable DAW sketches** without stock-music licensing fees or black-box locked audio clips.

**CadenceAI** trains a deep **PyTorch LSTM** sequence model on genuine public-domain classical and ragtime/jazz MIDI scores (via `music21`), lets users steer generation with **custom note motifs, scale/key locks, tempo, and loop-ready tonic resolution**, visualizes the output in a **playhead-synced Piano Roll**, and exports both:
- **`.mid` (MIDI)** — drag directly into FL Studio, Ableton Live, Logic Pro, GarageBand, or MuseScore for full editing.
- **`.wav` (44.1 kHz Stereo PCM Audio)** — synthesized natively in Python/NumPy with 4 selectable timbres (`acoustic_piano`, `electric_piano`, `pluck_harp`, `warm_pad`) for immediate video/podcast use without requiring external FluidSynth binaries.

## Architecture & Pipeline
1. **MIDI Data Collection (`src/corpus.py`)**
   - Exports real public-domain scores from `music21`'s scholarly corpus (J.S. Bach, W.A. Mozart, L. van Beethoven, F. Chopin, and Scott Joplin) into `data/midi/classical/` and `data/midi/ragtime_jazz/`.
   - Supports user-uploaded `.mid`/`.midi` files in `data/midi/custom/` via CLI or the Web Studio.
2. **Musical Preprocessing (`src/preprocess.py`)**
   - Parses MIDI files with `music21` into chronological `Note`, `Chord`, and `Rest` events quantized onto a musical rhythmic grid (`0.25` to `4.0` quarter-note beats).
   - Encodes compound pitch-and-duration tokens (`N:C4|0.5`, `C:C4.E4.G4|1`, `R:0.5`) to preserve melody, harmony, and rhythm.
3. **Deep Learning Sequence Model (`src/model.py`)**
   - `MusicLSTM`: Embedding layer + 2-layer stacked LSTM + LayerNorm + Dropout + Linear projection trained with AdamW, cosine annealing, label smoothing, and gradient clipping.
   - Evaluates train/validation cross-entropy loss and perplexity per epoch, saving the best checkpoint to `models/music_lstm.pt`.
4. **Controllable Generation & Music-Theory Guardrails (`src/generator.py`)**
   - Supports custom seed motifs (typing or clicking the mini-piano), corpus piece seeding, temperature, top-k, and top-p (nucleus) sampling.
   - Optional **Scale / Key Lock** (`C Major`, `A Minor`, `G Major`, `D Dorian`, `F Major`, `E Minor`, `C Pentatonic`, `C Blues`) masks out-of-scale pitches during sampling.
   - Optional **Loop Resolution** resolves the final phrase onto the scale tonic.
5. **Polyphonic WAV Synthesizer (`src/synthesizer.py`)**
   - Parses MIDI events via `mido` and renders stereo 16-bit 44.1 kHz WAV audio with velocity-sensitive harmonics, ADSR envelopes, pitch-based stereo panning, subtle room ambiance, and soft-tanh peak limiting.
6. **Interactive Web Studio (`app.py` + `static/index.html`)**
   - FastAPI backend + HTML5 Canvas Piano Roll synced to the audio playhead, training loss chart, custom MIDI uploader, and live retraining controls.

## Project Structure
```text
CodeAlpha_MusicGeneration/
├── app.py                  # FastAPI Web Studio server
├── requirements.txt        # Python dependencies
├── src/
│   ├── cli.py              # CLI for collect, preprocess, train, generate, inspect
│   ├── config.py           # Paths and training/generation dataclasses
│   ├── corpus.py           # Public-domain MIDI corpus exporter & validator
│   ├── preprocess.py       # music21 MIDI tokenization & stream reconstruction
│   ├── model.py            # PyTorch MusicLSTM architecture & training loop
│   ├── generator.py        # Controllable sampling, scale masking, MIDI/WAV output
│   └── synthesizer.py      # Polyphonic MIDI-to-WAV synthesizer (mido + numpy)
├── static/
│   └── index.html          # Interactive Studio frontend
├── data/
│   ├── midi/               # Classical, Ragtime/Jazz, and custom MIDI files
│   └── processed/          # Tokenized corpus & vocabulary
├── models/                 # Trained PyTorch checkpoint, vocab, training metrics
├── outputs/                # Generated .mid, .wav, and metadata .json files
└── tests/
    └── test_pipeline.py    # Automated unit and API tests
```

## Quick Start

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Web Studio (Pre-Trained Model Included)
```bash
python app.py
```
Open `http://127.0.0.1:8000` in your browser to compose, visualize the piano roll, listen to synthesized WAV audio, and download `.mid` / `.wav` files.

### 3. Run Pipeline Steps via CLI
```bash
# 1. Export real MIDI dataset from music21 corpus
python -m src.cli collect

# 2. Preprocess MIDI files into musical tokens
python -m src.cli preprocess

# 3. Train the PyTorch LSTM model
python -m src.cli train --epochs 30

# 4. Generate a new composition (MIDI + WAV)
python -m src.cli generate --scale "D Dorian" --timbre electric_piano --tempo 92 --seed-notes "D4 F4 A4 C5"
```

### 4. Run Tests
```bash
pytest -v
```
