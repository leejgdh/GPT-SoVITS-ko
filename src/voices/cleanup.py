from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

from loguru import logger

from src.config.voice import load_voice_profile
from src.exceptions import CleanupError
from src.voices.weights import ACTIVE_WEIGHTS_DIR

_ARTIFACT_DIRS = ("step1", "step2", "step3", ACTIVE_WEIGHTS_DIR, "logs_s1", "logs_s2")
_ASR_DIR = "04_asr"
_RAW_AUDIO_DIR = "raw_audio"


@dataclass(frozen=True)
class CleanupTarget:
    path: str
    bytes: int


@dataclass(frozen=True)
class CleanupPlan:
    preserve: list[str]
    targets: list[CleanupTarget]

    @property
    def total_bytes(self) -> int:
        return sum(t.bytes for t in self.targets)


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _size_bytes(path: str) -> int:
    if os.path.isfile(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                continue
    return total


def _preserve_paths(voice_dir: str) -> set[str]:
    profile = load_voice_profile(voice_dir)
    if profile is None:
        raise CleanupError(f"voice.yaml 이 없어 정리 기준을 정할 수 없습니다: {voice_dir}")
    return profile.referenced_files


def _has_preserved_inside(dir_abs: str, preserve: set[str]) -> bool:
    prefix = dir_abs + os.sep
    return any(keep.startswith(prefix) for keep in preserve)


def _collect_unpreserved_files(dir_abs: str, preserve: set[str], targets: list[str]) -> None:
    for root, _, files in os.walk(dir_abs):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.abspath(fp) not in preserve:
                targets.append(fp)


def _step1_targets(step1_dir: str, preserve: set[str], targets: list[str]) -> None:
    for entry in sorted(os.listdir(step1_dir)):
        entry_path = os.path.join(step1_dir, entry)
        if entry == _ASR_DIR:
            continue
        if os.path.isfile(entry_path):
            if os.path.abspath(entry_path) not in preserve:
                targets.append(entry_path)
        elif _has_preserved_inside(os.path.abspath(entry_path), preserve):
            _collect_unpreserved_files(entry_path, preserve, targets)
        else:
            targets.append(entry_path)


def _target_paths(voice_dir: str, preserve: set[str], keep_raw: bool, keep_asr: bool) -> list[str]:
    targets: list[str] = []
    voice_abs = os.path.abspath(voice_dir)

    candidates = list(_ARTIFACT_DIRS)
    if not keep_raw:
        candidates.append(_RAW_AUDIO_DIR)

    for sub in candidates:
        full = os.path.join(voice_abs, sub)
        if not os.path.exists(full):
            continue
        if sub == "step1" and keep_asr:
            _step1_targets(full, preserve, targets)
        elif _has_preserved_inside(os.path.abspath(full), preserve):
            _collect_unpreserved_files(full, preserve, targets)
        else:
            targets.append(full)
    return targets


def _drop_nested(targets: list[str]) -> list[str]:
    dirs = {t for t in targets if os.path.isdir(t)}
    return [t for t in targets if not (os.path.isfile(t) and any(t.startswith(d + os.sep) for d in dirs))]


def plan_cleanup(voice_dir: str, *, keep_raw: bool, keep_asr: bool) -> CleanupPlan:
    if not os.path.isdir(voice_dir):
        raise CleanupError(f"voice 폴더가 없습니다: {voice_dir}")
    preserve = _preserve_paths(voice_dir)
    targets = _drop_nested(_target_paths(voice_dir, preserve, keep_raw, keep_asr))
    return CleanupPlan(
        preserve=sorted(preserve),
        targets=[CleanupTarget(path=t, bytes=_size_bytes(t)) for t in sorted(targets)],
    )


def _prune_empty_dirs(voice_dir: str) -> None:
    voice_abs = os.path.abspath(voice_dir)
    for root, dirs, files in os.walk(voice_abs, topdown=False):
        if os.path.abspath(root) == voice_abs:
            continue
        if not dirs and not files:
            try:
                os.rmdir(root)
            except OSError:
                pass


def execute_cleanup(voice_dir: str, plan: CleanupPlan) -> None:
    for target in plan.targets:
        try:
            if os.path.isdir(target.path):
                shutil.rmtree(target.path)
            elif os.path.exists(target.path):
                os.remove(target.path)
        except OSError as exc:
            logger.warning("삭제 실패 ({}): {}", target.path, exc)
    _prune_empty_dirs(voice_dir)
    logger.info("정리 완료 — 해제: {}", human_size(plan.total_bytes))
