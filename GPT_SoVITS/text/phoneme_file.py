from __future__ import annotations

from loguru import logger

from text import cleaned_text_to_sequence


def read_phonemes(phoneme_path: str) -> dict[str, list[str]]:
    with open(phoneme_path, encoding="utf8") as f:
        rows = [line.split("\t") for line in f.read().strip("\n").split("\n")]
    return {row[0]: row[1].split(" ") for row in rows if len(row) == 4}


def to_phoneme_ids(name: str, phonemes: list[str]) -> list[int] | None:
    try:
        return cleaned_text_to_sequence(phonemes)
    except Exception:
        logger.exception("음소를 id 로 바꾸지 못했습니다: {}", name)
        return None
