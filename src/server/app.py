from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from prometheus_client import make_asgi_app
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.config.config import load_config
from src.metrics import http_duration_seconds, http_requests_total, process_up
from src.jobs.runner import JobRunner
from src.jobs.store import JobStore
from src.server.context import ServiceContext
from src.server.idle_unloader import IdleUnloader
from src.server.paths import PROJECT_ROOT
from src.server.routers import all_routers
from src.server.speech.errors import openai_error
from src.voices.access import VoiceAccess

_UNMATCHED_PATH = "unmatched"


class _RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        rid = request.headers.get("X-Request-ID", uuid4().hex[:8])
        with logger.contextualize(request_id=rid):
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            return response


class _MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if request.url.path.startswith("/metrics"):
            return await call_next(request)

        t0 = time.monotonic()
        try:
            response = await call_next(request)
            result = "ok" if response.status_code < 500 else "error"
            return response
        except Exception:
            result = "error"
            raise
        finally:
            elapsed = time.monotonic() - t0
            labels = {"method": request.method, "path": _metric_path(request), "result": result}
            http_requests_total.labels(**labels).inc()
            http_duration_seconds.labels(**labels).observe(elapsed)


def _metric_path(request: Request) -> str:
    route = request.scope.get("route")
    if route is not None:
        return route.path
    return request.url.path if "endpoint" in request.scope else _UNMATCHED_PATH


def create_app() -> FastAPI:
    config_path = Path(os.environ.get("TTS_SERVICE_CONFIG", "config.yaml"))
    config = load_config(config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx = ServiceContext.create(config)
        ctx.warmup()
        app.state.context = ctx
        access = VoiceAccess()
        app.state.voice_access = access
        jobs = JobRunner(JobStore(Path(config.jobs_dir)), ctx, access, PROJECT_ROOT, config.voices_dir)
        jobs.start()
        app.state.jobs = jobs
        unloader = (
            IdleUnloader(ctx, config.model_idle_unload_seconds)
            if config.model_idle_unload_seconds > 0 else None
        )
        if unloader is not None:
            unloader.start()
        process_up.set(1)
        logger.info("tts-service 시작 (voices={})", len(ctx.voices))
        try:
            yield
        finally:
            process_up.set(0)
            if unloader is not None:
                await unloader.stop()
            await jobs.stop()
            ctx.close()
            logger.info("tts-service 종료")

    app = FastAPI(
        title="GPT-SoVITS TTS Service",
        lifespan=lifespan,
        docs_url="/swagger",
        redoc_url=None,
    )
    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        if not request.url.path.startswith("/v1/"):
            return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})
        first = exc.errors()[0]
        loc = [str(x) for x in first["loc"] if x != "body"]
        return openai_error(400, first["msg"], param=".".join(loc) or None, code="invalid_value")

    app.add_middleware(_MetricsMiddleware)
    app.add_middleware(_RequestIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for r in all_routers:
        app.include_router(r)
    app.mount("/metrics", make_asgi_app())
    return app
