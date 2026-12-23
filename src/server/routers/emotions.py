from __future__ import annotations

import os
import shutil
from dataclasses import replace

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from src.config.voice import EmotionRef, VoiceProfile, save_voice_profile
from src.server.context import ServiceContext
from src.server.deletion import DeleteResult, delete_each
from src.server.paths import validate_name
from src.server.routers.labels import get_label_path, read_labels
from src.server.stage_access import require_idle

router = APIRouter()

_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)


class EmotionMapRequest(BaseModel):
    label_index: int


class EmotionsDelete(BaseModel):
    emotions: list[str] = Field(min_length=1, max_length=100)


def _get_context(request: Request) -> ServiceContext:
    return request.app.state.context


def _require_trained(profile: VoiceProfile) -> None:
    if not profile.available:
        raise HTTPException(409, detail=f"voice '{profile.name}' 은(는) 학습이 끝나지 않아 감정을 등록할 수 없습니다")


def _replace_emotions(profile: VoiceProfile, voice_dir: str, emotions: dict[str, EmotionRef]) -> None:
    save_voice_profile(voice_dir, replace(profile, emotions=emotions))
    profile.emotions = emotions


@router.get("/voices/{name}/emotions")
async def list_emotions(request: Request, name: str):
    """voice에 등록된 감정 매핑 목록을 반환한다."""
    ctx = _get_context(request)
    profile = ctx.get_voice_profile(name)
    if profile is None:
        return JSONResponse(
            status_code=404,
            content={"message": f"voice '{name}' not found"},
        )

    emotions = {
        emo_name: {
            "ref_audio": os.path.basename(emo.ref_audio),
            "ref_text": emo.ref_text,
        }
        for emo_name, emo in profile.emotions.items()
    }
    return JSONResponse(content={
        "voice": name,
        "emotions": emotions,
    })


@router.put("/voices/{name}/emotions/{emotion}")
async def set_emotion(
    request: Request, name: str, emotion: str,
    body: EmotionMapRequest,
):
    """라벨 인덱스를 감정에 매핑하여 voice.yaml에 저장한다."""
    ctx = _get_context(request)
    profile = ctx.get_voice_profile(name)
    if profile is None:
        return JSONResponse(
            status_code=404,
            content={"message": f"voice '{name}' not found"},
        )

    require_idle(request, name)
    _require_trained(profile)

    label_path = get_label_path(ctx.config.voices_dir, name)
    if not os.path.isfile(label_path):
        return JSONResponse(
            status_code=404,
            content={"message": f"라벨 파일을 찾을 수 없습니다: {name}"},
        )

    labels = read_labels(label_path)
    if body.label_index < 0 or body.label_index >= len(labels):
        return JSONResponse(
            status_code=400,
            content={
                "message": f"인덱스 범위 초과: {body.label_index}"
                f" (총 {len(labels)}개)",
            },
        )

    label = labels[body.label_index]
    voice_dir = os.path.join(ctx.config.voices_dir, name)

    ref_audio_path = label["path"]
    if not os.path.isabs(ref_audio_path):
        ref_audio_path = os.path.join(_PROJECT_ROOT, ref_audio_path)

    emotions = {**profile.emotions, emotion: EmotionRef(ref_audio=ref_audio_path, ref_text=label["text"])}
    _replace_emotions(profile, voice_dir, emotions)

    logger.info(
        "감정 매핑: voice={}, emotion={}, audio={}",
        name, emotion, os.path.basename(ref_audio_path),
    )

    return JSONResponse(content={
        "message": "감정 매핑 완료",
        "emotion": emotion,
        "ref_audio": os.path.basename(ref_audio_path),
        "ref_text": label["text"],
    })


@router.delete("/voices/{name}/emotions", response_model=DeleteResult)
async def delete_emotions(request: Request, name: str, body: EmotionsDelete) -> DeleteResult:
    """감정 매핑들을 삭제한다. 등록되지 않은 감정과 마지막 하나 남은 default 는 지우지 않고 ``failed`` 에 담는다."""
    ctx = _get_context(request)
    profile = ctx.get_voice_profile(name)
    if profile is None:
        raise HTTPException(404, detail=f"voice '{name}' not found")
    require_idle(request, name)
    voice_dir = os.path.join(ctx.config.voices_dir, name)

    async def delete(emotion: str) -> None:
        if emotion not in profile.emotions:
            raise HTTPException(404, detail=f"감정 '{emotion}'이 등록되어 있지 않습니다")
        if emotion == "default" and len(profile.emotions) == 1:
            raise HTTPException(400, detail="default 감정은 마지막 하나일 때 삭제할 수 없습니다")
        _replace_emotions(profile, voice_dir, {key: ref for key, ref in profile.emotions.items() if key != emotion})
        logger.info("감정 삭제: voice={}, emotion={}", name, emotion)

    return await delete_each(body.emotions, delete)


@router.post("/voices/{name}/emotions/{emotion}/upload")
async def upload_emotion_ref(
    request: Request,
    name: str,
    emotion: str,
    ref_text: str = Form(""),
    file: UploadFile = File(...),
):
    """외부 음성 파일을 업로드하여 감정 레퍼런스로 매핑한다."""
    ctx = _get_context(request)
    profile = ctx.get_voice_profile(name)
    if profile is None:
        return JSONResponse(
            status_code=404,
            content={"message": f"voice '{name}' not found"},
        )

    require_idle(request, name)
    _require_trained(profile)

    validate_name(emotion, "감정 이름")
    filename = validate_name(os.path.basename(file.filename or ""), "파일명")
    voice_dir = os.path.join(ctx.config.voices_dir, name)
    ref_dir = os.path.join(voice_dir, "ref_emotions")
    os.makedirs(ref_dir, exist_ok=True)

    safe_name = f"{emotion}_{filename}"
    dest = os.path.join(ref_dir, safe_name)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    emotions = {**profile.emotions, emotion: EmotionRef(ref_audio=dest, ref_text=ref_text)}
    _replace_emotions(profile, voice_dir, emotions)

    logger.info(
        "감정 레퍼런스 업로드: voice={}, emotion={}, file={}",
        name, emotion, safe_name,
    )

    return JSONResponse(content={
        "message": "업로드 완료",
        "emotion": emotion,
        "ref_audio": safe_name,
        "ref_text": ref_text,
    })
