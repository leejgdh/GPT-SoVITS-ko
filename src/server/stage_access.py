from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import HTTPException, Request

from src.config.voice import load_voice_profile
from src.dataset.stages import STAGES, Stage
from src.exceptions import VoiceBusyError
from src.server.paths import validate_name
from src.server.state import context_of, voice_access_of


def voice_dir_of(request: Request, name: str) -> Path:
    voice_dir = Path(context_of(request).config.voices_dir) / validate_name(name, "voice 이름")
    if not voice_dir.is_dir():
        raise HTTPException(404, detail=f"voice '{name}' 폴더가 없습니다")
    return voice_dir


def stage_of(key: str) -> Stage:
    stage = STAGES.get(key)
    if stage is None:
        raise HTTPException(404, detail=f"알 수 없는 단계: {key}")
    return stage


def stage_dir_of(voice_dir: Path, stage: Stage, version: str | None, *, create: bool = False) -> Path:
    if stage.versioned:
        if not version:
            raise HTTPException(400, detail=f"단계 '{stage.key}' 는 version 이 필요합니다")
        validate_name(version, "version")
    directory = stage.directory(voice_dir, version)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    elif not directory.is_dir():
        raise HTTPException(404, detail=f"단계 '{stage.key}' 폴더가 없습니다")
    return directory


@asynccontextmanager
async def edit_voice(request: Request, name: str) -> AsyncIterator[None]:
    try:
        async with voice_access_of(request).edit(name):
            yield
    except VoiceBusyError as exc:
        raise HTTPException(409, detail=str(exc)) from exc


def require_unreferenced(voice_dir: Path, target: Path) -> None:
    profile = load_voice_profile(str(voice_dir))
    if profile is None:
        return
    emotions = profile.emotions_using(str(target))
    if emotions:
        raise HTTPException(409, detail=f"감정 기준 음성으로 등록되어 있어 지울 수 없습니다: {', '.join(emotions)}")
    if os.path.abspath(target) in profile.referenced_files:
        raise HTTPException(409, detail=f"합성에 쓰는 가중치라 지울 수 없습니다: {target.name}")
