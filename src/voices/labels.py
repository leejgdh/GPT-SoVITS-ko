from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from loguru import logger

from src.atomic_file import atomic_write
from src.exceptions import InvalidLabelListError, StageFileExistsError

VOCAL_AUDIO_DIR = "step1/03_vocal"
FIELD_BREAKERS = ("|", "\t", "\n", "\r")
PENDING = "pending"
APPROVED = "approved"
REJECTED = "rejected"
LABEL_STATES = (PENDING, APPROVED, REJECTED)
_VOCAL_LABEL_FILE = "step1/04_asr/03_vocal.list"
_VOCAL_CATEGORY = "03_vocal"


@dataclass(frozen=True)
class Label:
    path: str
    category: str
    lang: str
    text: str
    state: str

    @property
    def audio_file(self) -> str:
        return os.path.basename(self.path)


def vocal_label_path(voice_dir: str | os.PathLike[str]) -> Path:
    return Path(voice_dir) / _VOCAL_LABEL_FILE


def read_labels(label_path: str | os.PathLike[str]) -> list[Label]:
    labels: list[Label] = []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 4:
                continue
            state = parts[4].strip() if len(parts) >= 5 else PENDING
            labels.append(Label(
                path=parts[0], category=parts[1], lang=parts[2], text=parts[3].strip(),
                state=state if state in LABEL_STATES else PENDING,
            ))
    return labels


def write_labels(label_path: str | os.PathLike[str], labels: Iterable[Label]) -> None:
    with atomic_write(label_path) as f:
        f.writelines(f"{lb.path}|{lb.category}|{lb.lang}| {lb.text}|{lb.state}\n" for lb in labels)


def remove_labels(label_path: str | os.PathLike[str], audio_file: str) -> list[Label]:
    labels = read_labels(label_path)
    removed = [label for label in labels if label.audio_file == audio_file]
    if removed:
        write_labels(label_path, [label for label in labels if label.audio_file != audio_file])
        logger.info("인식 목록에서 삭제: {} ({}줄)", audio_file, len(removed))
    return removed


def import_labels(voice_dir: Path, voice_dir_ref: str, stream: BinaryIO) -> None:
    target = vocal_label_path(voice_dir)
    if target.exists():
        raise StageFileExistsError("음성 인식 결과가 이미 있습니다. 지운 뒤에 올려 주세요")
    labels = [
        _parse_imported(number, line, voice_dir_ref)
        for number, line in enumerate(stream.read().decode("utf-8").splitlines(), start=1)
        if line.strip()
    ]
    if not labels:
        raise InvalidLabelListError("목록에 올릴 줄이 없습니다")
    vocal_dir = voice_dir / VOCAL_AUDIO_DIR
    missing = [label.audio_file for label in labels if not (vocal_dir / label.audio_file).is_file()]
    if missing:
        raise InvalidLabelListError(f"목록이 가리키는 음성 {len(missing)}개가 학습용 음성에 없습니다: {', '.join(missing[:3])}")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_labels(target, labels)
    logger.info("음성 인식 목록 저장: {} ({}줄)", target, len(labels))


def _parse_imported(number: int, line: str, voice_dir_ref: str) -> Label:
    parts = line.split("|")
    if len(parts) < 4:
        raise InvalidLabelListError(f"{number}번째 줄의 형식이 맞지 않습니다")
    state = parts[4].strip() if len(parts) >= 5 and parts[4].strip() else PENDING
    if state not in LABEL_STATES:
        raise InvalidLabelListError(f"{number}번째 줄의 상태가 올바르지 않습니다: {state}")
    audio_file = re.split(r"[\\/]", parts[0].strip())[-1]
    return Label(
        path=f"{voice_dir_ref}/{VOCAL_AUDIO_DIR}/{audio_file}", category=_VOCAL_CATEGORY,
        lang=parts[2].strip(), text=parts[3].strip(), state=state,
    )
