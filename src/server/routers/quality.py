from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from loguru import logger
from pydantic import BaseModel

from src.server.context import ServiceContext
from src.server.paths import PROJECT_ROOT, validate_name
from src.server.state import context_of
from src.voices.quality_labels import (
    BAD,
    GOOD,
    UNLABELED,
    count_labels,
    list_audio,
    quality_labels_path,
    read_quality_labels,
    vocal_dir_of,
    write_quality_labels,
)

api_router = APIRouter(prefix="/voice-checker", tags=["voice-checker"])
page_router = APIRouter(tags=["voice-checker"])

_LABELER_HTML = PROJECT_ROOT / "tools" / "voice-checker" / "tools" / "labeler.html"


def _require_vc(request: Request) -> ServiceContext:
    ctx = context_of(request)
    if ctx.config.voice_checker is None:
        raise HTTPException(
            503, detail="Voice Checker가 설정되지 않았습니다. config.yaml에 voice_checker 섹션을 추가하세요.",
        )
    return ctx


def _voice_dir(ctx: ServiceContext, voice: str) -> Path:
    return Path(ctx.config.voices_dir) / validate_name(voice, "voice 이름")


def _require_vocal_dir(ctx: ServiceContext, voice: str) -> Path:
    vocal_dir = vocal_dir_of(_voice_dir(ctx, voice))
    if not vocal_dir.is_dir():
        raise HTTPException(404, detail=f"'{voice}' 의 step1/03_vocal 디렉토리가 없습니다")
    return vocal_dir


@page_router.get("/voice-checker/labeling", response_class=HTMLResponse)
async def voice_checker_labeling_page(request: Request):
    """Voice Checker CNN 학습용 라벨링 UI를 서빙한다."""
    _require_vc(request)
    with open(_LABELER_HTML, encoding="utf-8") as f:
        html = f.read()
    html = html.replace('value="http://localhost:9880"', 'value=""')
    html = html.replace(
        "document.addEventListener('DOMContentLoaded', init);",
        "document.addEventListener('DOMContentLoaded', () => {"
        " $('#server-url').value = window.location.origin;"
        " init();"
        " });",
    )
    return HTMLResponse(content=html)


@api_router.get("/{voice}/files")
async def list_files(voice: str, request: Request):
    """voice의 step1/03_vocal 오디오 파일 목록 + 라벨 + 통계를 반환한다."""
    ctx = _require_vc(request)
    vocal_dir = _require_vocal_dir(ctx, voice)
    labels = read_quality_labels(quality_labels_path(_voice_dir(ctx, voice)))
    files = [{"name": path.name, "label": labels.get(path.name, UNLABELED)} for path in list_audio(vocal_dir)]
    return {"files": files, "counts": count_labels([entry["label"] for entry in files])}


@api_router.get("/{voice}/files/{name}/audio")
async def get_audio(voice: str, name: str, request: Request):
    """오디오 파일을 스트리밍한다."""
    ctx = _require_vc(request)
    vocal_dir = _require_vocal_dir(ctx, voice)
    audio_path = vocal_dir / name
    if not audio_path.exists():
        raise HTTPException(404, detail=f"파일 없음: {name}")
    return FileResponse(audio_path, media_type="audio/wav")


class LabelUpdate(BaseModel):
    label: str


@api_router.patch("/{voice}/files/{name}/label")
async def update_label(voice: str, name: str, body: LabelUpdate, request: Request):
    """파일의 라벨을 변경한다."""
    if body.label not in (GOOD, BAD, UNLABELED):
        raise HTTPException(400, detail="label은 good, bad, unlabeled 중 하나여야 합니다")

    ctx = _require_vc(request)
    vocal_dir = _require_vocal_dir(ctx, voice)
    if not (vocal_dir / name).exists():
        raise HTTPException(404, detail=f"파일 없음: {name}")

    labels_path = quality_labels_path(_voice_dir(ctx, voice))
    write_quality_labels(labels_path, read_quality_labels(labels_path) | {name: body.label})

    logger.info("{}/{} -> {}", voice, name, body.label)
    return {"name": name, "label": body.label}
