from __future__ import annotations

import random
from typing import TypeVar

from loguru import logger

_MIN_TRAIN_SAMPLES = 100

Sample = TypeVar("Sample")


class NotEnoughSamplesError(Exception):
    pass


def split_validation(samples: list[Sample], val_ratio: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    if len(samples) < 2:
        raise NotEnoughSamplesError(f"학습용과 검증용으로 나눌 음성이 2개 이상 필요합니다: {len(samples)}개")
    val_count = max(1, round(len(samples) * val_ratio))
    val_indices = set(random.Random(seed).sample(range(len(samples)), val_count))
    train = [sample for index, sample in enumerate(samples) if index not in val_indices]
    val = [sample for index, sample in enumerate(samples) if index in val_indices]
    logger.info("학습 음성: {}개, 검증 음성: {}개", len(train), len(val))
    return train, val


def fill_to_minimum(samples: list[Sample]) -> list[Sample]:
    if len(samples) >= _MIN_TRAIN_SAMPLES:
        return samples
    return samples * max(2, _MIN_TRAIN_SAMPLES // len(samples))
