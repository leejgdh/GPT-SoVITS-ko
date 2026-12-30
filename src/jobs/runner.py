from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from loguru import logger

from src.jobs.kinds import KINDS, JobKind, build_argv
from src.jobs.models import CANCELED, FAILED, INTERRUPTED, QUEUED, RUNNING, SUCCEEDED, Job, JobStep
from src.jobs.store import JobStore
from src.metrics import job_duration_seconds, jobs_total
from src.voices.access import VoiceAccess

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_STEP_START = re.compile(r">>> (?P<label>.+) 시작$")
_STEP_DONE = re.compile(r"<<< (?P<label>.+) 완료 \((?P<seconds>\d+)초\)$")
_STEP_FAILED = re.compile(r"<<< (?P<label>.+) 실패 \(exit=(?P<code>-?\d+)\)$")
_READ_BYTES = 65536
_TERMINATE_GRACE_SECONDS = 10.0
_EXIT_POLL_SECONDS = 0.1
_DEAD_STATES = frozenset({"Z", "X"})
_RESTART_ERROR = "서버가 다시 시작되어 중단됐습니다"


class ModelHost(Protocol):
    def suspend_synthesis(self) -> None: ...

    def resume_synthesis(self) -> None: ...

    async def unload_models(self) -> bool: ...

    async def reload_voices(self) -> int: ...


@dataclass(frozen=True)
class _Execution:
    task: asyncio.Task[None]
    finished: asyncio.Event

    def interrupt(self) -> None:
        if not self.task.cancelling():
            self.task.cancel()


def _has_live_member(process_group: int) -> bool:
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _parent, group = stat_path.read_text().rpartition(")")[2].split()[:3]
        except OSError:
            continue
        if int(group) == process_group and state not in _DEAD_STATES:
            return True
    return False


async def _wait_group_exit(process: asyncio.subprocess.Process, grace_seconds: float) -> bool:
    deadline = time.monotonic() + grace_seconds
    while process.returncode is None or _has_live_member(process.pid):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_EXIT_POLL_SECONDS)
    return True


async def _terminate(process: asyncio.subprocess.Process) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        if await _wait_group_exit(process, _TERMINATE_GRACE_SECONDS):
            return
    logger.error("job 프로세스가 종료되지 않았습니다: pid={}", process.pid)


class JobRunner:
    def __init__(
        self, store: JobStore, host: ModelHost, access: VoiceAccess, project_root: Path, voices_dir: str,
    ) -> None:
        self._store = store
        self._host = host
        self._access = access
        self._root = project_root
        self._voices_dir = voices_dir
        self._jobs: dict[str, Job] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._execution: _Execution | None = None
        self._stopping = False

    def start(self) -> None:
        for job in self._store.load_all():
            if job.active:
                self._finish(job, INTERRUPTED, error=_RESTART_ERROR)
            self._jobs[job.id] = job
        self._worker = asyncio.create_task(self._work())

    async def stop(self) -> None:
        self._stopping = True
        if self._worker is None:
            return
        if self._execution is None:
            self._worker.cancel()
        else:
            self._execution.interrupt()
        with contextlib.suppress(asyncio.CancelledError):
            await self._worker
        self._worker = None

    @property
    def store(self) -> JobStore:
        return self._store

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list_jobs(self, voice: str | None, status: str | None) -> list[Job]:
        jobs = [
            j for j in self._jobs.values()
            if (voice is None or j.voice == voice) and (status is None or j.status == status)
        ]
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    def submit(self, voice: str, kind: str, params: dict) -> Job:
        job = Job(
            id=uuid4().hex[:12], voice=voice, kind=kind, params=params,
            status=QUEUED, created_at=time.time(),
        )
        self._access.reserve_job(voice, job.id)
        try:
            self._store.save(job)
        except BaseException:
            self._access.release_job(voice, job.id)
            raise
        self._jobs[job.id] = job
        self._queue.put_nowait(job.id)
        logger.info("job 등록: id={} voice={} kind={}", job.id, voice, kind)
        return job

    async def cancel(self, job_id: str) -> Job | None:
        job = self._jobs.get(job_id)
        if job is None or not job.active:
            return job
        if job.status == QUEUED:
            self._finish(job, CANCELED)
        elif (execution := self._execution) is not None:
            execution.interrupt()
            await execution.finished.wait()
        return job

    async def _work(self) -> None:
        while not self._stopping:
            job = self._jobs[await self._queue.get()]
            if job.status == QUEUED:
                await self._run(job)

    async def _run(self, job: Job) -> None:
        kind = KINDS[job.kind]
        job.status = RUNNING
        job.started_at = time.time()
        self._persist(job)
        if kind.uses_gpu:
            self._host.suspend_synthesis()
        task = asyncio.create_task(self._execute(job, kind))
        self._execution = _Execution(task=task, finished=asyncio.Event())
        try:
            await asyncio.wait({task})
            if job.exit_code is not None:
                await self._refresh_voices()
        finally:
            if kind.uses_gpu:
                self._host.resume_synthesis()
            status, error = self._outcome(job, task)
            self._finish(job, status, error=error)
            self._execution.finished.set()
            self._execution = None

    def _outcome(self, job: Job, task: asyncio.Task[None]) -> tuple[str, str | None]:
        if task.cancelled():
            return (INTERRUPTED, _RESTART_ERROR) if self._stopping else (CANCELED, None)
        if (error := task.exception()) is not None:
            logger.opt(exception=error).error("job 실행 실패: {}", job.id)
            return FAILED, "실행 중 오류가 발생했습니다"
        if job.exit_code != 0:
            return FAILED, f"종료 코드 {job.exit_code}"
        return SUCCEEDED, None

    async def _execute(self, job: Job, kind: JobKind) -> None:
        if kind.uses_gpu:
            await self._host.unload_models()
        process = await self._spawn(job, kind)
        logger.info("job 시작: id={} pid={}", job.id, process.pid)
        try:
            await self._pump_output(job, process)
            await process.wait()
        except BaseException:
            await _terminate(process)
            raise
        finally:
            job.exit_code = process.returncode

    async def _spawn(self, job: Job, kind: JobKind) -> asyncio.subprocess.Process:
        voice_dir = self._voice_dir(job.voice)
        params = kind.params.model_validate(job.params)
        argv = build_argv(kind, voice_dir, params)
        return await asyncio.create_subprocess_exec(
            *argv,
            cwd=self._root,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=True,
        )

    def _voice_dir(self, voice: str) -> str:
        return os.path.join(self._voices_dir, voice)

    async def _pump_output(self, job: Job, process: asyncio.subprocess.Process) -> None:
        assert process.stdout is not None
        partial = ""
        with open(self._store.log_path(job.id), "a", encoding="utf-8") as log:
            while chunk := await process.stdout.read(_READ_BYTES):
                text = _ANSI.sub("", chunk.decode("utf-8", errors="replace")).replace("\r", "\n")
                log.write(text)
                log.flush()
                *lines, partial = (partial + text).split("\n")
                if any([self._track_step(job, line) for line in lines]):
                    self._persist(job)

    @staticmethod
    def _track_step(job: Job, line: str) -> bool:
        line = line.rstrip()
        if m := _STEP_START.search(line):
            job.steps.append(JobStep(label=m["label"], status=RUNNING))
            return True
        for pattern, status in ((_STEP_DONE, SUCCEEDED), (_STEP_FAILED, FAILED)):
            if m := pattern.search(line):
                step = next((s for s in reversed(job.steps) if s.label == m["label"] and s.status == RUNNING), None)
                if step is None:
                    step = JobStep(label=m["label"], status=status)
                    job.steps.append(step)
                step.status = status
                step.seconds = float(m["seconds"]) if status == SUCCEEDED else None
                return True
        return False

    def _persist(self, job: Job) -> None:
        try:
            self._store.save(job)
        except Exception:
            logger.exception("job 상태 저장 실패: {}", job.id)

    async def _refresh_voices(self) -> None:
        try:
            await self._host.reload_voices()
        except Exception:
            logger.exception("job 종료 후 voice 재스캔 실패")

    def _finish(self, job: Job, status: str, *, error: str | None = None) -> None:
        job.status = status
        job.finished_at = time.time()
        job.error = error
        self._access.release_job(job.voice, job.id)
        self._persist(job)
        if job.started_at is not None:
            jobs_total.labels(kind=job.kind, result=status).inc()
            job_duration_seconds.labels(kind=job.kind, result=status).observe(job.finished_at - job.started_at)
        logger.info("job 종료: id={} status={} exit={}", job.id, status, job.exit_code)
