from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class FileStamp:
    path: str
    modified_ns: int
    size: int

    @classmethod
    def of(cls, path: str) -> FileStamp:
        try:
            stat = os.stat(path)
        except OSError:
            return cls(path, 0, 0)
        return cls(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=256)
def content_digest(source: FileStamp) -> str:
    if source.size == 0:
        return ""
    with open(source.path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
