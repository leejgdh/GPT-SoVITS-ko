from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO
from uuid import uuid4


@contextmanager
def atomic_write(target: str | os.PathLike[str], *, binary: bool = False) -> Iterator[IO]:
    path = Path(target)
    pending = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with open(pending, "xb" if binary else "x", encoding=None if binary else "utf-8") as f:
            yield f
        os.replace(pending, path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
