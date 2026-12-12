"""FastAPI web server for the CodeAlpha AI Music Generation Studio."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import GenerateConfig, ProjectPaths, TrainConfig
from src.corpus import inspect_midi_dataset, validate_midi_file
from src.generator import SCALES, generate_composition, list_generated_compositions
from src.model import train_music_model
from src.preprocess import preprocess_corpus

PATHS = ProjectPaths()
PATHS.ensure_dirs()

app = FastAPI(
    title="CodeAlpha AI Music Generation Studio",
    description="LSTM-based MIDI music generation, scale-constrained motif studio, and polyphonic WAV synthesis.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(PATHS.static_dir)), name="static")

TIMBRES = [
    {"id": "acoustic_piano", "label": "Acoustic Grand Piano"},
    {"id": "electric_piano", "label": "Warm Electric Piano"},
    {"id": "pluck_harp", "label": "Plucked Harp / Synth"},
    {"id": "warm_pad", "label": "Ambient String Pad"},
]

_TRAIN_LOCK = threading.Lock()
_TRAIN_STATE: dict[str, Any] = {
    "running": False,
    "error": None,
    "current_epoch": 0,
    "total_epochs": 0,
    "history": [],
}


class GenerateRequest(BaseModel):
    num_tokens: int = Field(default=96, ge=16, le=256)
    temperature: float = Field(default=0.85, ge=0.2, le=2.0)
    top_k: int = Field(default=16, ge=0, le=100)
    top_p: float = Field(default=0.92, ge=0.1, le=1.0)
    tempo_bpm: int = Field(default=108, ge=45, le=200)
    scale: str = Field(default="Free")
    loop_resolve: bool = Field(default=True)
    timbre: str = Field(default="acoustic_piano")
    seed_notes: str = Field(default="")
    seed_piece: str = Field(default="")
    random_seed: int | None = Field(default=None)
    title: str = Field(default="")


class TrainRequest(BaseModel):
    epochs: int = Field(default=20, ge=3, le=100)
    batch_size: int = Field(default=64, ge=8, le=256)
    seq_length: int = Field(default=32, ge=8, le=128)
    hidden_size: int = Field(default=192, ge=64, le=512)
    learning_rate: float = Field(default=2e-3, ge=1e-4, le=5e-2)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = PATHS.static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    dataset = inspect_midi_dataset(PATHS)
    metrics = None
    if PATHS.metrics_file.exists():
        metrics = json.loads(PATHS.metrics_file.read_text(encoding="utf-8"))

    seed_pieces: list[dict[str, Any]] = []
    if PATHS.tokens_file.exists():
        tokens_data = json.loads(PATHS.tokens_file.read_text(encoding="utf-8"))
        for p in tokens_data.get("pieces", []):
            seed_pieces.append(
                {
                    "file": p["file"],
                    "genre": p.get("genre", "unknown"),
                    "key": p.get("key", "Unknown"),
                    "length": p.get("length", 0),
                }
            )

    return {
        "model_ready": PATHS.checkpoint_file.exists() and PATHS.vocab_file.exists(),
        "dataset": {
            "total_midi_files": dataset["total_midi_files"],
            "genres": dataset["genres"],
            "processed_stats": dataset["processed_stats"],
            "files": dataset["files"][:60],
        },
        "metrics": metrics,
        "scales": list(SCALES.keys()),
        "timbres": TIMBRES,
        "seed_pieces": seed_pieces,
        "compositions": list_generated_compositions(PATHS),
        "training_state": _TRAIN_STATE,
    }


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    if not PATHS.checkpoint_file.exists():
        raise HTTPException(
            status_code=400,
            detail="No trained model checkpoint found. Train the model first.",
        )
    if req.scale not in SCALES:
        raise HTTPException(status_code=400, detail=f"Unsupported scale: {req.scale}")
    valid_timbres = {t["id"] for t in TIMBRES}
    if req.timbre not in valid_timbres:
        raise HTTPException(status_code=400, detail=f"Unsupported timbre: {req.timbre}")

    cfg = GenerateConfig(
        num_tokens=req.num_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        tempo_bpm=req.tempo_bpm,
        scale=req.scale,
        loop_resolve=req.loop_resolve,
        timbre=req.timbre,
        seed_notes=req.seed_notes,
        seed_piece=req.seed_piece,
        random_seed=req.random_seed,
        title=req.title,
    )
    return generate_composition(config=cfg, paths=PATHS)


@app.get("/api/compositions/{comp_id}")
def get_composition(comp_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", comp_id):
        raise HTTPException(status_code=400, detail="Invalid composition ID.")
    meta_path = PATHS.outputs_dir / f"{comp_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Composition not found.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


@app.delete("/api/compositions/{comp_id}")
def delete_composition(comp_id: str) -> dict[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", comp_id):
        raise HTTPException(status_code=400, detail="Invalid composition ID.")
    deleted = False
    for ext in (".mid", ".wav", ".json"):
        p = PATHS.outputs_dir / f"{comp_id}{ext}"
        if p.exists():
            p.unlink()
            deleted = True
    if not deleted:
        raise HTTPException(status_code=404, detail="Composition not found.")
    return {"status": "deleted", "id": comp_id}


@app.get("/api/outputs/{filename}")
def get_output_file(filename: str) -> FileResponse:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(mid|wav)", filename):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (PATHS.outputs_dir / filename).resolve()
    if target.parent != PATHS.outputs_dir.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="Output file not found.")
    media_type = "audio/wav" if filename.endswith(".wav") else "audio/midi"
    return FileResponse(path=str(target), media_type=media_type, filename=filename)


@app.post("/api/dataset/upload")
async def upload_midi(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_name = Path(file.filename or "upload.mid").name
    if not raw_name.lower().endswith((".mid", ".midi")):
        raise HTTPException(status_code=400, detail="Only .mid or .midi files are accepted.")

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    custom_dir = PATHS.midi_dir / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    dest = custom_dir / safe_name

    content = await file.read()
    if len(content) == 0 or len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="MIDI file must be between 1 byte and 5 MB.")

    dest.write_bytes(content)
    if not validate_midi_file(dest):
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid MIDI score with notes.")

    return {"status": "uploaded", "file": safe_name, "path": f"data/midi/custom/{safe_name}"}


@app.post("/api/dataset/preprocess")
def run_preprocess() -> dict[str, Any]:
    payload = preprocess_corpus(paths=PATHS)
    return {"status": "preprocessed", "stats": payload["stats"]}


@app.post("/api/train")
def start_training(req: TrainRequest) -> dict[str, Any]:
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Training is already in progress.")

    _TRAIN_STATE.update(
        {
            "running": True,
            "error": None,
            "current_epoch": 0,
            "total_epochs": req.epochs,
            "history": [],
        }
    )

    def _worker() -> None:
        try:
            if not PATHS.tokens_file.exists():
                preprocess_corpus(paths=PATHS)
            cfg = TrainConfig(
                epochs=req.epochs,
                batch_size=req.batch_size,
                seq_length=req.seq_length,
                hidden_size=req.hidden_size,
                learning_rate=req.learning_rate,
            )

            def _cb(rec: dict[str, Any]) -> None:
                _TRAIN_STATE["current_epoch"] = rec["epoch"]
                _TRAIN_STATE["history"].append(rec)

            train_music_model(config=cfg, paths=PATHS, progress_callback=_cb)
        except Exception as exc:
            _TRAIN_STATE["error"] = str(exc)
        finally:
            _TRAIN_STATE["running"] = False
            _TRAIN_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "started", "total_epochs": req.epochs}


@app.get("/api/train/status")
def get_training_status() -> dict[str, Any]:
    return _TRAIN_STATE


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
