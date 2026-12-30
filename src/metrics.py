from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

_NS = "tts_service"

process_up = Gauge(
    f"{_NS}_up",
    "1 if the process is running and the lifespan has started.",
)

http_requests_total = Counter(
    f"{_NS}_http_requests_total",
    "Total HTTP requests handled, labelled by route template and result.",
    ["method", "path", "result"],
)

http_duration_seconds = Histogram(
    f"{_NS}_http_duration_seconds",
    "HTTP request duration end-to-end (middleware).",
    ["method", "path", "result"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

synthesis_duration_seconds = Histogram(
    f"{_NS}_synthesis_duration_seconds",
    "End-to-end /v1/audio/speech synthesis duration (voice switch + inference + encode).",
    ["voice", "result"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0),
)

synthesis_chars = Histogram(
    f"{_NS}_synthesis_chars",
    "Input text length (chars) per /v1/audio/speech synthesis. Combined with duration "
    "it yields chars-per-second throughput.",
    ["voice"],
    buckets=(16, 32, 64, 128, 256, 512, 1024, 2048),
)

synthesis_bytes = Histogram(
    f"{_NS}_synthesis_bytes",
    "Output audio payload size (bytes) per /v1/audio/speech synthesis.",
    ["voice"],
    buckets=(
        32 * 1024, 64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024,
        1 * 1024 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024,
        8 * 1024 * 1024,
    ),
)

voice_switch_total = Counter(
    f"{_NS}_voice_switch_total",
    "Voice profile switches performed (load weights into VRAM).",
    ["voice"],
)

active_voice = Gauge(
    f"{_NS}_active_voice",
    "1 if the given voice is currently loaded in memory, else 0.",
    ["voice"],
)


__all__ = [
    "process_up",
    "http_requests_total",
    "http_duration_seconds",
    "synthesis_duration_seconds",
    "synthesis_chars",
    "synthesis_bytes",
    "voice_switch_total",
    "active_voice",
]

jobs_total = Counter(
    f"{_NS}_jobs_total",
    "Finished pipeline jobs by kind and final status.",
    ["kind", "result"],
)

job_duration_seconds = Histogram(
    f"{_NS}_job_duration_seconds",
    "Pipeline job run time (start to finish) by kind and final status.",
    ["kind", "result"],
    buckets=(10, 30, 60, 180, 600, 1800, 3600, 7200, 14400, 28800),
)
