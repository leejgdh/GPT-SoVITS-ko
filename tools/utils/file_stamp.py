from __future__ import annotations

import os
from dataclasses import dataclass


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
