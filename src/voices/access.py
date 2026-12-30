from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from src.exceptions import VoiceBusyError


@dataclass
class _Occupancy:
    jobs: set[str] = field(default_factory=set)
    editors: int = 0
    edit_turn: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def idle(self) -> bool:
        return not self.jobs and self.editors == 0


class VoiceAccess:
    def __init__(self) -> None:
        self._occupancies: dict[str, _Occupancy] = {}

    def reserve_job(self, voice: str, job_id: str) -> None:
        occupancy = self._occupancies.setdefault(voice, _Occupancy())
        if occupancy.editors:
            raise VoiceBusyError(f"voice '{voice}' 의 자료를 바꾸는 중입니다")
        occupancy.jobs.add(job_id)

    def release_job(self, voice: str, job_id: str) -> None:
        occupancy = self._occupancies.get(voice)
        if occupancy is None:
            return
        occupancy.jobs.discard(job_id)
        self._forget_if_idle(voice, occupancy)

    @asynccontextmanager
    async def edit(self, voice: str) -> AsyncIterator[None]:
        occupancy = self._occupancies.setdefault(voice, _Occupancy())
        if occupancy.jobs:
            raise VoiceBusyError(f"voice '{voice}' 에 대기 중이거나 실행 중인 job 이 있습니다")
        occupancy.editors += 1
        try:
            async with occupancy.edit_turn:
                yield
        finally:
            occupancy.editors -= 1
            self._forget_if_idle(voice, occupancy)

    def _forget_if_idle(self, voice: str, occupancy: _Occupancy) -> None:
        if occupancy.idle:
            self._occupancies.pop(voice, None)
