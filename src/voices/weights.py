from __future__ import annotations

import os
import shutil
from dataclasses import replace
from datetime import datetime, timezone

from loguru import logger

from src.config.config import find_latest_weight
from src.config.voice import (
    VoiceProfile,
    WeightPair,
    base_sovits_path,
    load_voice_profile,
    save_voice_profile,
)
from tools.model_versions import MODEL_VERSIONS
from tools.utils.download import ensure_pretrained

ACTIVE_WEIGHTS_DIR = "weights"


def _training_dir(voice_dir: str, version: str) -> str:
    return os.path.join(voice_dir, "step3", version)


def _is_inside(directory: str, path: str) -> bool:
    return os.path.abspath(path).startswith(os.path.abspath(directory) + os.sep)


def find_trained_weights(voice_dir: str, version: str) -> WeightPair | None:
    trained = _training_dir(voice_dir, version)
    gpt = find_latest_weight(os.path.join(trained, "02_gpt_weights"), "*.ckpt")
    sovits = find_latest_weight(os.path.join(trained, "04_sovits_weights"), "*.pth")
    if sovits is None and not MODEL_VERSIONS[version].finetune_sovits:
        sovits = ensure_pretrained(MODEL_VERSIONS[version].sovits)
    if gpt is None or sovits is None:
        return None
    return WeightPair(gpt=gpt, sovits=sovits)


def _copy_into(directory: str, path: str) -> str:
    return shutil.copyfile(path, os.path.join(directory, os.path.basename(path)))


def activate_weights(voice_dir: str, profile: VoiceProfile, version: str) -> None:
    trained = profile.versions[version]
    released_at = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    release_dir = os.path.join(voice_dir, ACTIVE_WEIGHTS_DIR, f"{version}-{released_at}")
    os.makedirs(release_dir)
    try:
        active = WeightPair(
            gpt=_copy_into(release_dir, trained.gpt),
            sovits=trained.sovits if trained.sovits == base_sovits_path(version) else _copy_into(release_dir, trained.sovits),
        )
        save_voice_profile(voice_dir, replace(profile, versions={**profile.versions, version: active}))
    except OSError:
        shutil.rmtree(release_dir, ignore_errors=True)
        raise
    logger.info("합성에 쓸 가중치 등록: {}", release_dir)
    _remove_superseded(voice_dir)


def _remove_superseded(voice_dir: str) -> None:
    profile = load_voice_profile(voice_dir)
    if profile is None:
        return
    root = os.path.join(voice_dir, ACTIVE_WEIGHTS_DIR)
    for entry in sorted(os.listdir(root)):
        release_dir = os.path.join(root, entry)
        if not os.path.isdir(release_dir) or any(_is_inside(release_dir, path) for path in profile.referenced_files):
            continue
        try:
            shutil.rmtree(release_dir)
            logger.info("쓰지 않는 가중치 삭제: {}", release_dir)
        except OSError as exc:
            logger.warning("쓰지 않는 가중치 삭제 실패 ({}): {}", release_dir, exc)


def move_active_out_of_training(voice_dir: str, version: str) -> None:
    profile = load_voice_profile(voice_dir)
    if profile is None or version not in profile.versions:
        return
    active = (profile.versions[version].gpt, profile.versions[version].sovits)
    if not any(_is_inside(_training_dir(voice_dir, version), path) for path in active):
        return
    missing = [path for path in active if not os.path.isfile(path)]
    if missing:
        logger.warning("voice.yaml 이 가리키는 가중치가 없습니다: {}", ", ".join(missing))
        return
    activate_weights(voice_dir, profile, version)
