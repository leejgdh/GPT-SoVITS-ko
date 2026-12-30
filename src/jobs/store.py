from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from loguru import logger

from src.atomic_file import atomic_write
from src.jobs.models import Job, JobStep

_JOB_FILE = "job.json"
_LOG_FILE = "job.log"
_MAX_PARTIAL_CHAR_BYTES = 3


class JobStore:
    def __init__(self, jobs_dir: Path) -> None:
        self._dir = jobs_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    def log_path(self, job_id: str) -> Path:
        return self._dir / job_id / _LOG_FILE

    def save(self, job: Job) -> None:
        directory = self._dir / job.id
        directory.mkdir(exist_ok=True)
        with atomic_write(directory / _JOB_FILE) as f:
            json.dump(asdict(job), f, ensure_ascii=False)

    def load_all(self) -> list[Job]:
        jobs: list[Job] = []
        for path in sorted(self._dir.glob(f"*/{_JOB_FILE}")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                data["steps"] = [JobStep(**s) for s in data["steps"]]
                jobs.append(Job(**data))
            except Exception:
                logger.exception("job 상태 읽기 실패: {}", path)
        return jobs

    def read_log(self, job_id: str, offset: int, max_bytes: int) -> tuple[str, int]:
        path = self.log_path(job_id)
        if not path.is_file():
            return "", offset
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(max_bytes)
        cut = len(data)
        for trim in range(_MAX_PARTIAL_CHAR_BYTES + 1):
            try:
                data[:len(data) - trim].decode("utf-8")
            except UnicodeDecodeError:
                continue
            cut = len(data) - trim
            break
        return data[:cut].decode("utf-8", errors="replace"), offset + cut
