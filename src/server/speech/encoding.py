from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from typing import Protocol

import av
import numpy as np
import soundfile as sf

from src.exceptions import AudioEncodingError

_UNKNOWN_LENGTH = 0xFFFFFFFF
_PCM_FORMAT = 1
_MONO = 1
_SAMPLE_BYTES = 2
_COMPRESSED_BIT_RATE = 192_000


class StreamEncoder(Protocol):
    def encode(self, samples: np.ndarray) -> bytes: ...

    def finish(self) -> bytes: ...


@dataclass(frozen=True)
class AudioFormat:
    content_type: str
    encode: Callable[[np.ndarray, int], bytes]
    open_stream: Callable[[int], StreamEncoder]


class _RawStream:
    def __init__(self, header: bytes) -> None:
        self._header = header

    def encode(self, samples: np.ndarray) -> bytes:
        header, self._header = self._header, b""
        return header + samples.tobytes()

    def finish(self) -> bytes:
        return b""


class _ByteSink:
    def __init__(self) -> None:
        self._written = bytearray()

    def write(self, data: bytes) -> int:
        self._written += data
        return len(data)

    def take(self) -> bytes:
        taken, self._written = bytes(self._written), bytearray()
        return taken


class _CompressedStream:
    def __init__(self, codec: str, container: str, sample_rate: int) -> None:
        self._codec = codec
        self._sample_rate = sample_rate
        self._sent_samples = 0
        self._sink = _ByteSink()
        try:
            self._container = av.open(
                self._sink, "w", format=container, container_options={"flush_packets": "1"},
            )
            self._stream = self._container.add_stream(
                codec, rate=sample_rate, layout="mono", bit_rate=_COMPRESSED_BIT_RATE,
            )
        except av.FFmpegError as exc:
            raise self._failure() from exc

    def encode(self, samples: np.ndarray) -> bytes:
        frame = av.AudioFrame.from_ndarray(samples[np.newaxis], format="s16", layout="mono")
        frame.sample_rate = self._sample_rate
        frame.pts = self._sent_samples
        self._sent_samples += len(samples)
        return self._write(frame)

    def finish(self) -> bytes:
        tail = self._write(None)
        try:
            self._container.close()
        except av.FFmpegError as exc:
            raise self._failure() from exc
        return tail + self._sink.take()

    def _write(self, frame: av.AudioFrame | None) -> bytes:
        try:
            self._container.mux(self._stream.encode(frame))
        except av.FFmpegError as exc:
            raise self._failure() from exc
        return self._sink.take()

    def _failure(self) -> AudioEncodingError:
        return AudioEncodingError(f"{self._codec} 인코딩 실패 (sample_rate={self._sample_rate})")


def apply_volume(samples: np.ndarray, volume: float) -> np.ndarray:
    if volume == 1.0:
        return samples
    limits = np.iinfo(np.int16)
    return np.clip(np.rint(samples.astype(np.float64) * volume), limits.min, limits.max).astype(np.int16)


def _encode_pcm(samples: np.ndarray, sample_rate: int) -> bytes:
    return samples.tobytes()


def _encode_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, samples, sample_rate, format="wav")
    return buffer.getvalue()


def _encode_compressed(codec: str, container: str, samples: np.ndarray, sample_rate: int) -> bytes:
    stream = _CompressedStream(codec, container, sample_rate)
    return stream.encode(samples) + stream.finish()


def _open_pcm(sample_rate: int) -> _RawStream:
    return _RawStream(b"")


def _open_wav(sample_rate: int) -> _RawStream:
    return _RawStream(_wav_stream_header(sample_rate))


def _wav_stream_header(sample_rate: int) -> bytes:
    return b"".join((
        struct.pack("<4sI4s", b"RIFF", _UNKNOWN_LENGTH, b"WAVE"),
        struct.pack(
            "<4sIHHIIHH", b"fmt ", 16, _PCM_FORMAT, _MONO, sample_rate,
            sample_rate * _MONO * _SAMPLE_BYTES, _MONO * _SAMPLE_BYTES, _SAMPLE_BYTES * 8,
        ),
        struct.pack("<4sI", b"data", _UNKNOWN_LENGTH),
    ))


def _compressed_format(content_type: str, codec: str, container: str) -> AudioFormat:
    return AudioFormat(
        content_type, partial(_encode_compressed, codec, container), partial(_CompressedStream, codec, container),
    )


AUDIO_FORMATS: dict[str, AudioFormat] = {
    "mp3": _compressed_format("audio/mpeg", "libmp3lame", "mp3"),
    "wav": AudioFormat("audio/wav", _encode_wav, _open_wav),
    "aac": _compressed_format("audio/aac", "aac", "adts"),
    "pcm": AudioFormat("audio/pcm", _encode_pcm, _open_pcm),
}
