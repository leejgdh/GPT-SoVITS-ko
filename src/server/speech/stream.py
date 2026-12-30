from __future__ import annotations

import base64
import json
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import anyio
from fastapi.responses import StreamingResponse
from loguru import logger
from starlette.types import Receive, Scope, Send

from src.metrics import synthesis_bytes, synthesis_duration_seconds
from src.server.blocking import run_blocking
from src.server.context import ServiceContext, VoiceSelection
from src.server.speech.encoding import AudioFormat, StreamEncoder, apply_volume
from src.server.speech.errors import error_body

if TYPE_CHECKING:
    from GPT_SoVITS.TTS_infer_pack.TTS import SynthesizedAudio


@dataclass(frozen=True)
class SpeechChunk:
    audio: bytes
    words: dict | None = None


async def synthesize_chunks(
    ctx: ServiceContext, selection: VoiceSelection, req: dict, audio_format: AudioFormat, volume: float,
) -> AsyncGenerator[SpeechChunk]:
    async with ctx.lock:
        fragments = ctx.synthesize(selection, req)
        encoder: StreamEncoder | None = None
        sent_samples = 0
        while (audio := await run_blocking(next, fragments, None)) is not None:
            if encoder is None:
                encoder = audio_format.open_stream(audio.sample_rate)
            encoded = await run_blocking(_encode_fragment, encoder, audio, volume)
            words = _words_event(audio, sent_samples / audio.sample_rate) if req["word_timestamps"] else None
            yield SpeechChunk(encoded, words)
            sent_samples += len(audio.samples)
    if encoder is not None:
        yield SpeechChunk(await run_blocking(encoder.finish))


async def speech_events(
    first: SpeechChunk | None, rest: AsyncGenerator[SpeechChunk], voice_name: str, text: str, started_at: float,
) -> AsyncGenerator[str]:
    result = "canceled"
    total = 0
    try:
        chunk = first
        while chunk is not None:
            total += len(chunk.audio)
            if chunk.words is not None:
                yield _sse(chunk.words)
            if chunk.audio:
                yield _sse({"type": "speech.audio.delta", "audio": base64.b64encode(chunk.audio).decode()})
            chunk = await anext(rest, None)
        result = "ok"
    except Exception:
        result = "error"
        logger.exception("TTS 스트리밍 합성 실패")
        yield _sse(error_body("tts failed", error_type="server_error", code="synthesis_failed"))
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


class SpeechStream(StreamingResponse):
    def __init__(self, events: AsyncGenerator[str], chunks: AsyncGenerator[SpeechChunk]) -> None:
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


def _encode_fragment(encoder: StreamEncoder, audio: SynthesizedAudio, volume: float) -> bytes:
    return encoder.encode(apply_volume(audio.samples, volume))


def _words_event(audio: SynthesizedAudio, offset: float) -> dict:
    return {
        "type": "speech.audio.words",
        "sample_rate": audio.sample_rate,
        "words": [
            {"word": w.text, "start": round(offset + w.start, 3), "end": round(offset + w.end, 3)}
            for w in audio.words
        ],
    }


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"
