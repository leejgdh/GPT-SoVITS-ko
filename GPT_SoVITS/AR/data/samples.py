from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd
from loguru import logger

from text import cleaned_text_to_sequence

SEMANTIC_HZ = 25
_MIN_PHONEMES_PER_SEC = 3
_MAX_PHONEMES_PER_SEC = 25
_MIN_TRAIN_SAMPLES = 100


class NotEnoughSamplesError(Exception):
    pass


@dataclass(frozen=True)
class SemanticSample:
    name: str
    semantic_ids: list[int]
    phoneme_ids: list[int]


def _read_phonemes(phoneme_path: str) -> dict[str, list[str]]:
    with open(phoneme_path, encoding="utf8") as f:
        rows = [line.split("\t") for line in f.read().strip("\n").split("\n")]
    return {row[0]: row[1].split(" ") for row in rows if len(row) == 4}


def _to_phoneme_ids(name: str, phonemes: list[str]) -> list[int] | None:
    try:
        return cleaned_text_to_sequence(phonemes)
    except Exception:
        logger.exception("음소를 id 로 바꾸지 못했습니다: {}", name)
        return None


def load_samples(phoneme_path: str, semantic_path: str, max_sec: int) -> list[SemanticSample]:
    phonemes = _read_phonemes(phoneme_path)
    semantics = pd.read_csv(semantic_path, delimiter="\t", encoding="utf-8")
    logger.info("semantic_data_len: {}, phoneme_data_len: {}", len(semantics), len(phonemes))

    samples: list[SemanticSample] = []
    missing = too_long = bad_ratio = 0
    for name, semantic in zip(semantics.iloc[:, 0], semantics.iloc[:, 1]):
        phoneme_ids = _to_phoneme_ids(name, phonemes[name]) if name in phonemes else None
        if phoneme_ids is None:
            missing += 1
            continue
        semantic_ids = [int(token) for token in semantic.split(" ")]
        if len(semantic_ids) > max_sec * SEMANTIC_HZ:
            too_long += 1
            continue
        phonemes_per_sec = len(phoneme_ids) / (len(semantic_ids) / SEMANTIC_HZ)
        if (
            len(phoneme_ids) > max_sec * SEMANTIC_HZ / 2.5
            or not _MIN_PHONEMES_PER_SEC <= phonemes_per_sec <= _MAX_PHONEMES_PER_SEC
        ):
            bad_ratio += 1
            continue
        samples.append(SemanticSample(name, semantic_ids, phoneme_ids))

    if missing > 0:
        logger.warning("시맨틱 데이터 중 음소 데이터에 없는 항목: {}개", missing)
    if too_long > 0:
        logger.info("{}초 초과 오디오 필터링: {}개", max_sec, too_long)
    if bad_ratio > 0:
        logger.info(
            "phoneme/sec 범위({}-{}) 밖 오디오 필터링: {}개",
            _MIN_PHONEMES_PER_SEC, _MAX_PHONEMES_PER_SEC, bad_ratio,
        )
    return samples


def split_samples(
    samples: list[SemanticSample], val_ratio: float, seed: int,
) -> tuple[list[SemanticSample], list[SemanticSample]]:
    if len(samples) < 2:
        raise NotEnoughSamplesError(f"학습용과 검증용으로 나눌 음성이 2개 이상 필요합니다: {len(samples)}개")
    val_count = max(1, round(len(samples) * val_ratio))
    val_indices = set(random.Random(seed).sample(range(len(samples)), val_count))
    train = [sample for index, sample in enumerate(samples) if index not in val_indices]
    val = [sample for index, sample in enumerate(samples) if index in val_indices]
    logger.info("학습 음성: {}개, 검증 음성: {}개", len(train), len(val))
    return train, val


def fill_to_minimum(samples: list[SemanticSample]) -> list[SemanticSample]:
    if len(samples) >= _MIN_TRAIN_SAMPLES:
        return samples
    return samples * max(2, _MIN_TRAIN_SAMPLES // len(samples))
