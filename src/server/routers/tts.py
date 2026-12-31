from __future__ import annotations

import time

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from GPT_SoVITS.TTS_infer_pack.text_segmentation_method import get_method_names
from src.config.voice import VoiceProfile
from src.exceptions import SynthesisSuspendedError
from src.metrics import (
    synthesis_bytes,
    synthesis_chars,
    synthesis_duration_seconds,
)
from src.server.blocking import run_blocking
from src.server.context import ServiceContext, VoiceSelection
from src.server.paths import is_within
from src.server.speech.encoding import AUDIO_FORMATS, AudioFormat, apply_volume
from src.server.speech.errors import openai_error, suspended_error
from src.server.speech.stream import SpeechStream, speech_events, synthesize_chunks
from src.server.state import context_of
from tools.model_versions import MODEL_VERSIONS

router = APIRouter()


class SpeechRequest(BaseModel):
    model: str
    input: str
    voice: str
    version: str | None = None
    style_voice: str | None = None
    response_format: str = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    stream_format: str = "audio"
    word_timestamps: bool = False
    emotion: str = "default"
    text_lang: str = "ko"
    ref_audio_path: str | None = None
    prompt_text: str | None = None
    prompt_lang: str | None = None
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    text_split_method: str = "cut5"
    batch_size: int = 1
    batch_threshold: float = 0.75
    split_bucket: bool = True
    fragment_interval: float = 0.3
    seed: int = -1
    parallel_infer: bool = True
    repetition_penalty: float = 1.35
    sample_steps: int | None = Field(default=None, gt=0)
    super_sampling: bool = False
    overlap_length: int = 2
    min_chunk_length: int = 16
    volume: float = 1.0


_STREAM_FORMATS = ("audio", "sse")


def _check_params(
    body: SpeechRequest,
    req: dict,
    supported_languages: list[str],
    cut_method_names: list[str],
) -> JSONResponse | None:
    if not body.input:
        return openai_error(400, "input is required", param="input")
    if body.response_format not in AUDIO_FORMATS:
        return openai_error(
            400,
            f"response_format: {body.response_format} is not supported"
            f" (supported: {', '.join(AUDIO_FORMATS)})",
            param="response_format", code="unsupported_format",
        )
    if body.stream_format not in _STREAM_FORMATS:
        return openai_error(
            400,
            f"stream_format: {body.stream_format} is not supported"
            f" (supported: {', '.join(_STREAM_FORMATS)})",
            param="stream_format", code="unsupported_format",
        )
    if body.word_timestamps and body.stream_format != "sse":
        return openai_error(
            400, "word_timestamps 는 stream_format 이 sse 일 때만 쓸 수 있습니다", param="word_timestamps",
        )
    if not req.get("ref_audio_path"):
        return openai_error(400, "ref_audio_path is required", param="ref_audio_path")
    if body.text_lang.lower() not in supported_languages:
        return openai_error(
            400, f"text_lang: {body.text_lang} is not supported", param="text_lang",
        )
    if not req.get("prompt_lang"):
        return openai_error(400, "prompt_lang is required", param="prompt_lang")
    if req["prompt_lang"].lower() not in supported_languages:
        return openai_error(
            400, f"prompt_lang: {req['prompt_lang']} is not supported", param="prompt_lang",
        )
    if body.text_split_method not in cut_method_names:
        return openai_error(
            400, f"text_split_method: {body.text_split_method} is not supported",
            param="text_split_method",
        )
    return None


def _synthesize_whole(
    ctx: ServiceContext, selection: VoiceSelection, req: dict, audio_format: AudioFormat, volume: float,
) -> bytes:
    [audio] = ctx.synthesize(selection, req)
    return audio_format.encode(apply_volume(audio.samples, volume), audio.sample_rate)


def _find_voice(ctx: ServiceContext, name: str, param: str) -> VoiceProfile | JSONResponse:
    profile = ctx.get_voice_profile(name)
    if profile is None:
        return openai_error(404, f"voice '{name}' not found", param=param, code="voice_not_found")
    if not profile.available:
        return openai_error(
            503, f"voice '{name}'는 아직 학습이 완료되지 않았습니다",
            error_type="server_error", param=param, code="voice_unavailable",
        )
    return profile


def _check_version(
    version: str, voice: VoiceProfile, style: VoiceProfile, word_timestamps: bool,
) -> JSONResponse | None:
    for profile in (voice, style):
        if version not in profile.versions:
            return openai_error(
                400, f"voice '{profile.name}' 에 등록되지 않은 version 입니다: {version}"
                f" (등록된 version: {', '.join(profile.versions)})",
                param="version", code="version_unavailable",
            )
    model = MODEL_VERSIONS[version]
    if style.name != voice.name and not model.supports_style_voice:
        return openai_error(
            400, f"{version} 은 style_voice 를 지원하지 않습니다",
            param="style_voice", code="style_voice_unsupported",
        )
    if word_timestamps and not model.supports_word_timestamps:
        return openai_error(
            400, f"{version} 은 word_timestamps 를 지원하지 않습니다",
            param="word_timestamps", code="word_timestamps_unsupported",
        )
    return None


@router.post(
    "/v1/audio/speech",
    description="OpenAI 호환 음성 합성. `voice` 는 목소리, `style_voice` 는 말투를 가져올 Voice Profile 이름,"
    " `version` 은 합성에 쓸 모델 버전 (기본: voice 의 `default_version`)",
)
async def create_speech(request: Request, body: SpeechRequest):
    ctx = context_of(request)

    if ctx.tts_config is None:
        return openai_error(
            503,
            "TTS 파이프라인이 초기화되지 않았습니다. pretrained 모델을 설치하세요.",
            error_type="server_error", code="service_unavailable",
        )

    if ctx.synthesis_suspended:
        return suspended_error()

    logger.info(
        "TTS 요청: voice={}, version={}, style_voice={}, emotion={}, input='{}', lang={}, speed={}, volume={}, format={}, stream={}",
        body.voice, body.version, body.style_voice, body.emotion, body.input,
        body.text_lang, body.speed, body.volume, body.response_format, body.stream_format,
    )

    voice = _find_voice(ctx, body.voice, "voice")
    if isinstance(voice, JSONResponse):
        return voice
    style = _find_voice(ctx, body.style_voice, "style_voice") if body.style_voice else voice
    if isinstance(style, JSONResponse):
        return style
    version = body.version or voice.default_version
    unsupported = _check_version(version, voice, style, body.word_timestamps)
    if unsupported is not None:
        return unsupported
    selection = VoiceSelection(voice.name, style.name, version)

    if body.ref_audio_path and not is_within(ctx.config.voices_dir, body.ref_audio_path):
        return openai_error(
            400, "ref_audio_path 는 voices_dir 하위여야 합니다", param="ref_audio_path",
        )
    style_ref = style.get_emotion(body.emotion)
    req = body.model_dump(
        exclude={
            "model", "input", "voice", "version", "style_voice", "emotion", "response_format", "speed", "stream_format",
        },
    )
    req["text"] = body.input
    req["speed_factor"] = body.speed
    req["ref_audio_path"] = body.ref_audio_path or style_ref.ref_audio
    if style.name != voice.name:
        req["timbre_ref_audio_path"] = voice.get_emotion(body.emotion).ref_audio
    req["prompt_text"] = body.prompt_text if body.prompt_text is not None else style_ref.ref_text
    req["prompt_lang"] = body.prompt_lang or style.ref_lang
    volume = req.pop("volume")

    check_res = _check_params(body, req, ctx.tts_config.languages, get_method_names())
    if check_res is not None:
        return check_res

    audio_format = AUDIO_FORMATS[body.response_format]
    is_sse = body.stream_format == "sse"
    req["streaming_mode"] = False
    req["return_fragment"] = is_sse
    req["fixed_length_chunk"] = False

    synthesis_chars.labels(voice=body.voice).observe(len(body.input))

    started_at = time.monotonic()
    try:
        if is_sse:
            chunks = synthesize_chunks(ctx, selection, req, audio_format, volume)
            first = await anext(chunks, None)
            return SpeechStream(speech_events(first, chunks, body.voice, body.input, started_at), chunks)

        async with ctx.lock:
            audio_bytes = await run_blocking(_synthesize_whole, ctx, selection, req, audio_format, volume)

        synthesis_duration_seconds.labels(voice=body.voice, result="ok").observe(time.monotonic() - started_at)
        synthesis_bytes.labels(voice=body.voice).observe(len(audio_bytes))
        return Response(audio_bytes, media_type=audio_format.content_type)

    except SynthesisSuspendedError:
        return suspended_error()
    except Exception:
        synthesis_duration_seconds.labels(
            voice=body.voice, result="error"
        ).observe(time.monotonic() - started_at)
        logger.exception("TTS 합성 실패")
        return openai_error(
            500, "tts failed", error_type="server_error", code="synthesis_failed",
        )
