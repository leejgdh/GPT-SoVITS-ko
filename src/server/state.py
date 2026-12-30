from __future__ import annotations

from fastapi import Request

from src.jobs.runner import JobRunner
from src.server.context import ServiceContext
from src.voices.access import VoiceAccess


def context_of(request: Request) -> ServiceContext:
    return request.app.state.context


def jobs_of(request: Request) -> JobRunner:
    return request.app.state.jobs


def voice_access_of(request: Request) -> VoiceAccess:
    return request.app.state.voice_access
