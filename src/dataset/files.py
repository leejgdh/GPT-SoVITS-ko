from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"})
TEXT_SUFFIXES = frozenset({".txt", ".tsv", ".yaml", ".yml", ".json", ".log", ".list"})


@dataclass(frozen=True)
class StageSummary:
    exists: bool
    files: int
    bytes: int


@dataclass(frozen=True)
class FileEntry:
    name: str
    size: int
    modified: float
    duration: float | None


def list_audio_files(directory: str) -> list[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(name for name in os.listdir(directory) if Path(name).suffix.lower() in AUDIO_SUFFIXES)


def _iter_files(directory: Path, recursive: bool):
    if recursive:
        for root, _dirs, names in os.walk(directory):
            for name in names:
                yield Path(root) / name
    else:
        for entry in directory.iterdir():
            if entry.is_file():
                yield entry


def summarize(directory: Path, recursive: bool) -> StageSummary:
    if not directory.is_dir():
        return StageSummary(exists=False, files=0, bytes=0)
    files = 0
    total = 0
    for path in _iter_files(directory, recursive):
        files += 1
        total += path.stat().st_size
    return StageSummary(exists=True, files=files, bytes=total)


def audio_duration(path: Path, digits: int) -> float | None:
    try:
        info = sf.info(str(path))
        return round(info.frames / info.samplerate, digits)
    except Exception:
        return None


def list_files(
    directory: Path, recursive: bool, offset: int, limit: int,
) -> tuple[int, list[FileEntry]]:
    paths = sorted(_iter_files(directory, recursive), key=lambda p: p.relative_to(directory).as_posix())
    entries: list[FileEntry] = []
    for path in paths[offset:offset + limit]:
        stat = path.stat()
        entries.append(FileEntry(
            name=path.relative_to(directory).as_posix(),
            size=stat.st_size,
            modified=stat.st_mtime,
            duration=audio_duration(path, 2) if path.suffix.lower() in AUDIO_SUFFIXES else None,
        ))
    return len(paths), entries
