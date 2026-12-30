from __future__ import annotations

import base64
import json
import subprocess
import time
import wave
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

import anyio
import numpy as np
import soundfile as sf
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field
from starlette.types import Receive, Scope, Send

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

if TYPE_CHECKING:
    from GPT_SoVITS.TTS_infer_pack.TTS import SynthesizedAudio

router = APIRouter()


class SpeechRequest(BaseModel):
    model: str
    input: str
    voice: str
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
    sample_steps: int = 32
    super_sampling: bool = False
    overlap_length: int = 2
    min_chunk_length: int = 16
    volume: float = 1.0


@dataclass(frozen=True)
class _SpeechChunk:
    audio: bytes
    words: dict | None = None


_RESPONSE_FORMATS: dict[str, tuple[str, str]] = {
    "mp3": ("mp3", "audio/mpeg"),
    "wav": ("wav", "audio/wav"),
    "aac": ("aac", "audio/aac"),
    "pcm": ("raw", "audio/pcm"),
}
_STREAM_FORMATS = ("audio", "sse")
_SHARED_REF_VERSIONS = frozenset({"v3", "v4"})


def _error_body(
    message: str, *, error_type: str, param: str | None = None, code: str | None = None,
) -> dict:
    return {"error": {"message": message, "type": error_type, "param": param, "code": code}}


def openai_error(
    status_code: int, message: str, *,
    param: str | None = None, code: str | None = None,
    error_type: str = "invalid_request_error",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_error_body(message, error_type=error_type, param=param, code=code),
    )


def _suspended_error() -> JSONResponse:
    return openai_error(
        503, "학습 작업이 진행 중이라 지금은 합성할 수 없습니다. 작업이 끝난 뒤 다시 요청하세요.",
        error_type="server_error", code="training_in_progress",
    )


def _pack_raw(io_buffer: BytesIO, data: np.ndarray, rate: int) -> BytesIO:
    io_buffer.write(data.tobytes())
    return io_buffer


def _pack_wav(io_buffer: BytesIO, data: np.ndarray, rate: int) -> BytesIO:
    io_buffer = BytesIO()
    sf.write(io_buffer, data, rate, format="wav")
    return io_buffer


def _pack_aac(io_buffer: BytesIO, data: np.ndarray, rate: int) -> BytesIO:
    process = subprocess.Popen(
        [
            "ffmpeg", "-f", "s16le", "-ar", str(rate), "-ac", "1",
            "-i", "pipe:0", "-c:a", "aac", "-b:a", "192k",
            "-vn", "-f", "adts", "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out, err = process.communicate(input=data.tobytes())
    if process.returncode != 0:
        msg = f"ffmpeg aac 인코딩 실패 (code={process.returncode}): {err.decode(errors='replace')[-300:]}"
        raise RuntimeError(msg)
    io_buffer.write(out)
    return io_buffer


def _pack_mp3(io_buffer: BytesIO, data: np.ndarray, rate: int) -> BytesIO:
    process = subprocess.Popen(
        [
            "ffmpeg", "-f", "s16le", "-ar", str(rate), "-ac", "1",
            "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "192k",
            "-vn", "-f", "mp3", "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out, err = process.communicate(input=data.tobytes())
    if process.returncode != 0:
        msg = f"ffmpeg mp3 인코딩 실패 (code={process.returncode}): {err.decode(errors='replace')[-300:]}"
        raise RuntimeError(msg)
    io_buffer.write(out)
    return io_buffer


def _pack_audio(
    io_buffer: BytesIO, data: np.ndarray,
    rate: int, media_type: str,
) -> BytesIO:
    packers = {"aac": _pack_aac, "mp3": _pack_mp3, "wav": _pack_wav}
    packer = packers.get(media_type, _pack_raw)
    io_buffer = packer(io_buffer, data, rate)
    io_buffer.seek(0)
    return io_buffer


def _wave_header_chunk(frame_input: bytes = b"", channels: int = 1,
                       sample_width: int = 2, sample_rate: int = 32000) -> bytes:
    wav_buf = BytesIO()
    with wave.open(wav_buf, "wb") as vfout:
        vfout.setnchannels(channels)
        vfout.setsampwidth(sample_width)
        vfout.setframerate(sample_rate)
        vfout.writeframes(frame_input)
    wav_buf.seek(0)
    return wav_buf.read()


def _check_params(
    body: SpeechRequest,
    req: dict,
    supported_languages: list[str],
    cut_method_names: list[str],
) -> JSONResponse | None:
    if not body.input:
        return openai_error(400, "input is required", param="input")
    if body.response_format not in _RESPONSE_FORMATS:
        return openai_error(
            400,
            f"response_format: {body.response_format} is not supported"
            f" (supported: {', '.join(_RESPONSE_FORMATS)})",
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


def _apply_volume(audio: np.ndarray, volume: float) -> np.ndarray:
    if volume == 1.0:
        return audio
    limits = np.iinfo(np.int16)
    return np.clip(np.rint(audio.astype(np.float64) * volume), limits.min, limits.max).astype(np.int16)


def _encode(audio: np.ndarray, sample_rate: int, media_type: str, volume: float) -> bytes:
    return _pack_audio(BytesIO(), _apply_volume(audio, volume), sample_rate, media_type).getvalue()


def _synthesize_whole(
    ctx: ServiceContext, selection: VoiceSelection, req: dict, media_type: str, volume: float,
) -> bytes:
    [audio] = ctx.synthesize(selection, req)
    return _encode(audio.samples, audio.sample_rate, media_type, volume)


def _words_event(audio: SynthesizedAudio, offset: float) -> dict:
    return {
        "type": "speech.audio.words",
        "sample_rate": audio.sample_rate,
        "words": [
            {"word": w.text, "start": round(offset + w.start, 3), "end": round(offset + w.end, 3)}
            for w in audio.words
        ],
    }


async def _synthesize_chunks(
    ctx: ServiceContext, selection: VoiceSelection, req: dict, media_type: str, volume: float,
) -> AsyncGenerator[_SpeechChunk]:
    async with ctx.lock:
        fragments = ctx.synthesize(selection, req)
        first = True
        elapsed = 0.0
        while (audio := await run_blocking(next, fragments, None)) is not None:
            if first and media_type == "wav":
                yield _SpeechChunk(_wave_header_chunk(sample_rate=audio.sample_rate))
            first = False
            encoded = await run_blocking(_encode, audio.samples, audio.sample_rate, media_type, volume)
            yield _SpeechChunk(encoded, _words_event(audio, elapsed) if req["word_timestamps"] else None)
            elapsed += len(audio.samples) / audio.sample_rate


async def _sse_events(
    first: _SpeechChunk | None, rest: AsyncGenerator[_SpeechChunk], voice_name: str, text: str, started_at: float,
) -> AsyncGenerator[str]:
    result = "error"
    total = 0
    try:
        chunk = first
        while chunk is not None:
            total += len(chunk.audio)
            if chunk.words is not None:
                yield _sse(chunk.words)
            yield _sse({"type": "speech.audio.delta", "audio": base64.b64encode(chunk.audio).decode()})
            chunk = await anext(rest, None)
        result = "ok"
    except Exception:
        logger.exception("TTS 스트리밍 합성 실패")
        yield _sse(_error_body("tts failed", error_type="server_error", code="synthesis_failed"))
        return
    finally:
        await rest.aclose()
        synthesis_duration_seconds.labels(voice=voice_name, result=result).observe(
            time.monotonic() - started_at,
        )
    synthesis_bytes.labels(voice=voice_name).observe(total)
    yield _sse({"type": "speech.audio.done", "usage": {
        "input_tokens": len(text), "output_tokens": total, "total_tokens": len(text) + total,
    }})


class _SpeechStream(StreamingResponse):
    def __init__(self, events: AsyncGenerator[str], chunks: AsyncGenerator[_SpeechChunk]) -> None:
        super().__init__(events, media_type="text/event-stream")
        self._events = events
        self._chunks = chunks

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._events.aclose()
                await self._chunks.aclose()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _get_context(request: Request) -> ServiceContext:
    return request.app.state.context


def _find_voice(ctx: ServiceContext, name: str, param: str) -> VoiceProfile | JSONResponse:
    profile = ctx.get_voice_profile(name)
    if profile is None:
        return openai_error(404, f"voice '{name}' not found", param=param, code="voice_not_found")
    if not profile.available:
        return openai_error(
            503, f"voice '{name}'는 아직 학습이 완료되지 않았습니다 (available: false)",
            error_type="server_error", param=param, code="voice_unavailable",
        )
    return profile


def _style_mismatch(voice: VoiceProfile, style: VoiceProfile) -> JSONResponse | None:
    if style.name == voice.name:
        return None
    if voice.version != style.version:
        return openai_error(
            400, f"style_voice 의 version({style.version})이 voice 의 version({voice.version})과 다릅니다",
            param="style_voice", code="style_voice_unsupported",
        )
    if voice.version in _SHARED_REF_VERSIONS:
        return openai_error(
            400, f"{voice.version} 은 style_voice 를 지원하지 않습니다",
            param="style_voice", code="style_voice_unsupported",
        )
    return None


@router.post(
    "/v1/audio/speech",
    description="OpenAI 호환 음성 합성. `voice` 는 목소리, `style_voice` 는 말투를 가져올 Voice Profile 이름",
)
async def create_speech(request: Request, body: SpeechRequest):
    ctx = _get_context(request)

    if ctx.tts_config is None:
        return openai_error(
            503,
            "TTS 파이프라인이 초기화되지 않았습니다. pretrained 모델을 설치하세요.",
            error_type="server_error", code="service_unavailable",
        )

    if ctx.synthesis_suspended:
        return _suspended_error()

    logger.info(
        "TTS 요청: voice={}, style_voice={}, emotion={}, input='{}', lang={}, speed={}, volume={}, format={}, stream={}",
        body.voice, body.style_voice, body.emotion, body.input,
        body.text_lang, body.speed, body.volume, body.response_format, body.stream_format,
    )

    voice = _find_voice(ctx, body.voice, "voice")
    if isinstance(voice, JSONResponse):
        return voice
    style = _find_voice(ctx, body.style_voice, "style_voice") if body.style_voice else voice
    if isinstance(style, JSONResponse):
        return style
    mismatch = _style_mismatch(voice, style)
    if mismatch is not None:
        return mismatch
    if body.word_timestamps and voice.version in _SHARED_REF_VERSIONS:
        return openai_error(
            400, f"{voice.version} 은 word_timestamps 를 지원하지 않습니다",
            param="word_timestamps", code="word_timestamps_unsupported",
        )
    selection = VoiceSelection(voice.name, style.name)

    if body.ref_audio_path and not is_within(ctx.config.voices_dir, body.ref_audio_path):
        return openai_error(
            400, "ref_audio_path 는 voices_dir 하위여야 합니다", param="ref_audio_path",
        )
    style_ref = style.get_emotion(body.emotion)
    req = body.model_dump(
        exclude={"model", "input", "voice", "style_voice", "emotion", "response_format", "speed", "stream_format"},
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

    media_type, content_type = _RESPONSE_FORMATS[body.response_format]
    is_sse = body.stream_format == "sse"
    req["streaming_mode"] = False
    req["return_fragment"] = is_sse
    req["fixed_length_chunk"] = False

    synthesis_chars.labels(voice=body.voice).observe(len(body.input))

    started_at = time.monotonic()
    try:
        if is_sse:
            chunks = _synthesize_chunks(ctx, selection, req, media_type, volume)
            first = await anext(chunks, None)
            return _SpeechStream(_sse_events(first, chunks, body.voice, body.input, started_at), chunks)

        async with ctx.lock:
            audio_bytes = await run_blocking(_synthesize_whole, ctx, selection, req, media_type, volume)

        synthesis_duration_seconds.labels(voice=body.voice, result="ok").observe(time.monotonic() - started_at)
        synthesis_bytes.labels(voice=body.voice).observe(len(audio_bytes))
        return Response(audio_bytes, media_type=content_type)

    except SynthesisSuspendedError:
        return _suspended_error()
    except Exception:
        synthesis_duration_seconds.labels(
            voice=body.voice, result="error"
        ).observe(time.monotonic() - started_at)
        logger.exception("TTS 합성 실패")
        return openai_error(
            500, "tts failed", error_type="server_error", code="synthesis_failed",
        )
