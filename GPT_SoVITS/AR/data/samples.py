from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from loguru import logger

from text.phoneme_file import read_phonemes, to_phoneme_ids

SEMANTIC_HZ = 25
_MIN_PHONEMES_PER_SEC = 3
_MAX_PHONEMES_PER_SEC = 25


@dataclass(frozen=True)
class SemanticSample:
    name: str
    semantic_ids: list[int]
    phoneme_ids: list[int]


def load_samples(phoneme_path: str, semantic_path: str, max_sec: int) -> list[SemanticSample]:
    phonemes = read_phonemes(phoneme_path)
    semantics = pd.read_csv(semantic_path, delimiter="\t", encoding="utf-8")
    logger.info("semantic_data_len: {}, phoneme_data_len: {}", len(semantics), len(phonemes))

    samples: list[SemanticSample] = []
    missing = too_long = bad_ratio = 0
    for name, semantic in zip(semantics.iloc[:, 0], semantics.iloc[:, 1]):
        phoneme_ids = to_phoneme_ids(name, phonemes[name]) if name in phonemes else None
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
