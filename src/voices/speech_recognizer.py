from __future__ import annotations

from pathlib import Path
from types import TracebackType

import httpx

from src.config.config import SpeechRecognitionConfig
from src.exceptions import SpeechRecognitionError


class SpeechRecognizer:
    def __init__(self, config: SpeechRecognitionConfig) -> None:
        if not config.url:
            raise SpeechRecognitionError("음성 인식 server 주소가 비어 있습니다 (WHISPER_URL)")
        self._options = {
            "language": config.language, "temperature": "0", "vad": "false", "response_format": "verbose_json",
        }
        self._client = httpx.Client(base_url=config.url, timeout=config.timeout_sec)

    def __enter__(self) -> SpeechRecognizer:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self._client.close()

    def transcribe(self, audio_path: Path) -> str:
        try:
            with open(audio_path, "rb") as audio:
                response = self._client.post("/inference", files={"file": (audio_path.name, audio)}, data=self._options)
            response.raise_for_status()
            segments = response.json()["segments"]
            return " ".join("".join(segment["text"] for segment in segments).split())
        except httpx.HTTPStatusError as exc:
            raise SpeechRecognitionError(f"음성 인식 실패: {audio_path.name}: {exc} — {exc.response.text}") from exc
        except httpx.HTTPError as exc:
            raise SpeechRecognitionError(f"음성 인식 server 에 요청하지 못했습니다: {self._client.base_url}: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise SpeechRecognitionError(f"음성 인식 응답의 형식이 맞지 않습니다: {audio_path.name}: {exc!r}") from exc
