from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.config.voice import VoiceProfile
from src.server.state import context_of
from tools.model_versions import MODEL_VERSIONS

router = APIRouter()


def _summary(profile: VoiceProfile) -> dict:
    models = [MODEL_VERSIONS[version] for version in profile.versions]
    return {
        "name": profile.name,
        "version": profile.default_version,
        "versions": [
            {
                "name": model.name,
                "style_voice": model.supports_style_voice,
                "word_timestamps": model.supports_word_timestamps,
            }
            for model in models
        ],
        "ref_lang": profile.ref_lang,
        "available": profile.available,
    }


@router.get("/voices", description="등록된 voice 목록을 반환한다. `version` 은 합성 요청에 version 이 없을 때 쓰는 버전이다.")
async def list_voices(request: Request):
    ctx = context_of(request)
    current = ctx.current_selection
    return JSONResponse(content={
        "voices": [_summary(profile) for profile in ctx.voices.values()],
        "current_voice": current.voice if current else None,
        "current_style_voice": current.style_voice if current else None,
        "current_version": current.version if current else None,
    })


@router.get("/voices/{name}", description="특정 voice의 상세 정보를 반환한다.")
async def get_voice(request: Request, name: str):
    ctx = context_of(request)
    profile = ctx.get_voice_profile(name)
    if profile is None:
        return JSONResponse(
            status_code=404,
            content={"message": f"voice '{name}' not found"},
        )
    return JSONResponse(content={**_summary(profile), "emotions": profile.emotion_names})
