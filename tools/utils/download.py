from __future__ import annotations

import os
import shutil

from loguru import logger

PRETRAINED_DIR = "GPT_SoVITS/pretrained_models"
_GPT_SOVITS_REPO = "lj1995/GPT-SoVITS"


def download_from_hf(
    repo_id: str,
    *,
    filename: str | None = None,
    subfolder: str | None = None,
    local_dir: str | None = None,
    allow_patterns: list[str] | None = None,
    revision: str | None = None,
) -> str:
    from huggingface_hub import hf_hub_download, snapshot_download

    if filename:
        path_desc = f"{subfolder}/{filename}" if subfolder else filename
        logger.info("HuggingFace 다운로드: {}/{}", repo_id, path_desc)
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            subfolder=subfolder,
            revision=revision,
        )
    else:
        logger.info("HuggingFace 다운로드: {} -> {}", repo_id, local_dir)
        return snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            allow_patterns=allow_patterns,
            revision=revision,
        )


def ensure_file(
    local_path: str,
    repo_id: str,
    filename: str,
    *,
    subfolder: str | None = None,
    revision: str | None = None,
) -> str:
    if os.path.exists(local_path):
        return local_path

    local_dir = os.path.dirname(local_path)
    os.makedirs(local_dir, exist_ok=True)

    cached_path = download_from_hf(repo_id, filename=filename, subfolder=subfolder, revision=revision)
    shutil.copy2(cached_path, local_path)

    if not os.path.exists(local_path):
        raise FileNotFoundError(f"다운로드 후에도 파일을 찾을 수 없습니다: {local_path}")

    return local_path


def pretrained_path(name: str) -> str:
    return os.path.join(PRETRAINED_DIR, name)


def ensure_pretrained(name: str) -> str:
    subfolder, filename = os.path.split(name)
    return ensure_file(pretrained_path(name), _GPT_SOVITS_REPO, filename=filename, subfolder=subfolder or None)


def ensure_dir(
    local_dir: str,
    repo_id: str,
    *,
    allow_patterns: list[str] | None = None,
) -> str:
    if os.path.isdir(local_dir) and os.listdir(local_dir):
        return local_dir

    download_from_hf(repo_id, local_dir=local_dir, allow_patterns=allow_patterns)

    return local_dir
