from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import BinaryIO

import yaml
from loguru import logger

from src.atomic_file import atomic_write
from src.exceptions import (
    InvalidFileNameError,
    StageFileExistsError,
    UnsupportedFileError,
    VoiceExistsError,
)
from src.voices.labels import FIELD_BREAKERS

RAW_AUDIO_DIR = "raw_audio"
_EMOTION_AUDIO_DIR = "ref_emotions"
_VOICE_YAML = "voice.yaml"


def ensure_voice_yaml(voice_dir: str) -> None:
    yaml_path = os.path.join(voice_dir, _VOICE_YAML)
    if os.path.exists(yaml_path):
        return
    name = os.path.basename(os.path.abspath(voice_dir))
    os.makedirs(voice_dir, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"name": name, "available": False}, f, allow_unicode=True, sort_keys=False)
    logger.info("voice.yaml 초기 생성: {} (available: false)", yaml_path)


def create_voice(voices_dir: str, name: str) -> Path:
    voice_dir = Path(voices_dir) / name
    if voice_dir.exists():
        raise VoiceExistsError(f"voice '{name}' 이(가) 이미 있습니다")
    (voice_dir / RAW_AUDIO_DIR).mkdir(parents=True)
    ensure_voice_yaml(str(voice_dir))
    return voice_dir


def remove_voice(voices_dir: str, name: str) -> None:
    voice_dir = Path(voices_dir) / name
    shutil.rmtree(voice_dir)
    logger.info("voice 삭제: {}", voice_dir)


def save_stage_file(directory: Path, filename: str, stream: BinaryIO, accepts: frozenset[str]) -> None:
    if Path(filename).suffix.lower() not in accepts:
        raise UnsupportedFileError(f"이 단계에 올릴 수 없는 파일입니다: {filename}")
    if any(ch in filename for ch in FIELD_BREAKERS):
        raise InvalidFileNameError(f"파일 이름에 쓸 수 없는 문자가 있습니다: {filename}")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.exists():
        raise StageFileExistsError(f"같은 이름의 파일이 이미 있습니다: {filename}")
    with atomic_write(target, binary=True) as f:
        shutil.copyfileobj(stream, f)
    logger.info("파일 저장: {}", target)


def save_emotion_audio(voice_dir: Path, emotion: str, filename: str, stream: BinaryIO) -> Path:
    directory = voice_dir / _EMOTION_AUDIO_DIR
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{emotion}_{filename}"
    with atomic_write(target, binary=True) as f:
        shutil.copyfileobj(stream, f)
    logger.info("감정 기준 음성 저장: {}", target)
    return target


def remove_stage_file(directory: Path, filename: str) -> bool:
    target = directory / filename
    if not target.is_file():
        return False
    target.unlink()
    logger.info("파일 삭제: {}", target)
    return True
