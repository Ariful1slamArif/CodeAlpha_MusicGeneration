"""CodeAlpha Music Generation with AI package."""

from __future__ import annotations

import os
from pathlib import Path


def _ensure_accessible_music21_appdata() -> None:
    """Redirect APPDATA for music21 if the system AppData directory is inaccessible."""
    appdata = os.environ.get("APPDATA")
    fallback = Path(__file__).resolve().parent.parent / "data" / ".music21"
    if not appdata:
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["APPDATA"] = str(fallback)
        return
    try:
        probe = Path(appdata) / "music21-settings.xml"
        probe.exists()
    except PermissionError:
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["APPDATA"] = str(fallback)


_ensure_accessible_music21_appdata()
