from __future__ import annotations

import os
from dataclasses import dataclass

from loguru import logger

from text.phoneme_file import read_phonemes, to_phoneme_ids

PHONEME_FILE = "name2text.txt"
SSL_DIR = "01_cnhubert"
WAV_DIR = "02_wav32k"
SV_DIR = "04_sv"
_BYTES_PER_FRAME = 2
_MIN_SEC = 0.6
_MAX_SEC = 54


@dataclass(frozen=True)
class SpeechSample:
    name: str
    phoneme_ids: list[int]
    spec_frames: int


def _feature_names(directory: str) -> set[str]:
    return {name.removesuffix(".pt") for name in os.listdir(directory)}


def load_speech_samples(exp_dir: str, sampling_rate: int, hop_length: int, *, with_sv: bool) -> list[SpeechSample]:
    phonemes = read_phonemes(os.path.join(exp_dir, PHONEME_FILE))
    wav_dir = os.path.join(exp_dir, WAV_DIR)
    names = set(phonemes) & _feature_names(os.path.join(exp_dir, SSL_DIR)) & set(os.listdir(wav_dir))
    if with_sv:
        names &= _feature_names(os.path.join(exp_dir, SV_DIR))

    samples: list[SpeechSample] = []
    bad_phonemes = bad_duration = 0
    for name in sorted(names):
        phoneme_ids = to_phoneme_ids(name, phonemes[name])
        if phoneme_ids is None:
            bad_phonemes += 1
            continue
        size = os.path.getsize(os.path.join(wav_dir, name))
        if not _MIN_SEC < size / sampling_rate / _BYTES_PER_FRAME < _MAX_SEC:
            bad_duration += 1
            continue
        samples.append(SpeechSample(name, phoneme_ids, size // (_BYTES_PER_FRAME * hop_length)))

    logger.info(
        "음소 {}개, 사용할 음성 {}개 (음소 오류 {}개, 길이 {}~{}초 밖 {}개 제외)",
        len(phonemes), len(samples), bad_phonemes, _MIN_SEC, _MAX_SEC, bad_duration,
    )
    return samples
