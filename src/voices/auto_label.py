from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger
from tqdm import tqdm

from src.config.config import SpeechRecognitionConfig
from src.dataset.files import list_audio_files
from src.exceptions import SpeechRecognitionError
from src.voices.labels import (
    FIELD_BREAKERS,
    PENDING,
    REJECTED,
    VOCAL_AUDIO_DIR,
    VOCAL_CATEGORY,
    Label,
    vocal_label_path,
    write_labels,
)
from src.voices.speech_recognizer import SpeechRecognizer


def label_vocals(voice_dir: str, config: SpeechRecognitionConfig) -> None:
    vocal_dir = Path(voice_dir) / VOCAL_AUDIO_DIR
    names = list_audio_files(str(vocal_dir))
    if not names:
        raise SpeechRecognitionError(f"인식할 음성이 없습니다: {vocal_dir}")
    with SpeechRecognizer(config) as recognizer:
        labels = [_label(os.path.join(voice_dir, VOCAL_AUDIO_DIR, name), recognizer, config) for name in tqdm(names)]
    target = vocal_label_path(voice_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_labels(target, labels)
    rejected = sum(label.state == REJECTED for label in labels)
    logger.info("음성 인식 목록 저장: {} ({}줄, 자동 제외 {}줄)", target, len(labels), rejected)


def _label(path: str, recognizer: SpeechRecognizer, config: SpeechRecognitionConfig) -> Label:
    defect = _find_defect(path, config)
    text = "" if defect else _without_breakers(recognizer.transcribe(Path(path)))
    if not text:
        logger.warning("{} -> {} ({})", os.path.basename(path), REJECTED, defect or "인식한 문장 없음")
    return Label(
        path=path, category=VOCAL_CATEGORY, lang=config.language.upper(), text=text, state=PENDING if text else REJECTED,
    )


def _find_defect(path: str, config: SpeechRecognitionConfig) -> str | None:
    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        return f"읽기 실패: {exc}"
    if not np.isfinite(samples).all():
        return "NaN/Inf 포함"
    duration = len(samples) / sample_rate
    if duration < config.min_duration_sec:
        return f"너무 짧음 ({duration:.2f}초)"
    rms = float(np.sqrt(np.mean(samples.mean(axis=1) ** 2)))
    if rms < config.min_rms:
        return f"무음 (RMS={rms:.4f})"
    return None


def _without_breakers(text: str) -> str:
    for breaker in FIELD_BREAKERS:
        text = text.replace(breaker, " ")
    return " ".join(text.split())
