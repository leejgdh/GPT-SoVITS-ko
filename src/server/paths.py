from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException

PROJECT_ROOT = Path(os.path.abspath(__file__)).parents[2]


def validate_name(value: str, what: str = "이름") -> str:
    if (
        not value
        or value in (".", "..")
        or "/" in value
        or "\\" in value
        or "\0" in value
    ):
        raise HTTPException(400, detail=f"유효하지 않은 {what}: {value!r}")
    return value


def is_within(base: str, path: str) -> bool:
    base_real = os.path.realpath(base)
    path_real = os.path.realpath(path)
    return os.path.commonpath([base_real, path_real]) == base_real
