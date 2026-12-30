from __future__ import annotations

import json
import os
from pathlib import Path

from src.atomic_file import atomic_write

AUDIO_EXTS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a"})
GOOD = "good"
BAD = "bad"
UNLABELED = "unlabeled"


def vocal_dir_of(voice_dir: str | os.PathLike[str]) -> Path:
    return Path(voice_dir) / "step1" / "03_vocal"


def quality_labels_path(voice_dir: str | os.PathLike[str]) -> Path:
    return Path(voice_dir) / "quality_labels.json"


def list_audio(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def read_quality_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {entry["name"]: entry["label"] for entry in json.load(f).get("files", [])}


def write_quality_labels(path: Path, labels: dict[str, str]) -> None:
    files = [{"name": name, "label": label} for name, label in sorted(labels.items())]
    with atomic_write(path) as f:
        json.dump({"files": files}, f, ensure_ascii=False, indent=2)


def count_labels(labels: list[str]) -> dict[str, int]:
    return {label: labels.count(label) for label in (GOOD, BAD, UNLABELED)}
