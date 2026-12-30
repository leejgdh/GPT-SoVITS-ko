from __future__ import annotations

import os
import shutil

import requests
from loguru import logger

PRETRAINED_DIR = "GPT_SoVITS/pretrained_models"
_GPT_SOVITS_REPO = "lj1995/GPT-SoVITS"


def is_huggingface_accessible(timeout: float = 3.0) -> bool:
    try:
        requests.get("https://huggingface.co/api/models/gpt2", timeout=timeout)
        return True
    except Exception:
        return False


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


def download_from_modelscope(
    model_id: str,
    local_dir: str,
    **kwargs,
) -> str:
    from modelscope import snapshot_download

    logger.info("ModelScope 다운로드: {} -> {}", model_id, local_dir)
    return snapshot_download(model_id, local_dir=local_dir, **kwargs)


def ensure_file(
    local_path: str,
    repo_id: str,
    filename: str,
    *,
    subfolder: str | None = None,
    source: str = "hf",
    revision: str | None = None,
) -> str:
    if os.path.exists(local_path):
        return local_path

    local_dir = os.path.dirname(local_path)
    os.makedirs(local_dir, exist_ok=True)

    if source == "hf":
        cached_path = download_from_hf(repo_id, filename=filename, subfolder=subfolder, revision=revision)
        shutil.copy2(cached_path, local_path)
    else:
        download_from_modelscope(repo_id, local_dir)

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
    source: str = "hf",
) -> str:
    if os.path.isdir(local_dir) and os.listdir(local_dir):
        return local_dir

    if source == "hf":
        download_from_hf(repo_id, local_dir=local_dir, allow_patterns=allow_patterns)
    else:
        download_from_modelscope(repo_id, local_dir)

    return local_dir


_WHISPER_FILE_BASE = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
_WHISPER_FILE_V3 = ["config.json", "model.bin", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"]


def download_whisper_model(model_size: str) -> str:
    source = "HF" if is_huggingface_accessible() else "ModelScope"

    if source == "HF":
        repo_id, model_path = _resolve_whisper_hf(model_size)
        files = _WHISPER_FILE_V3 if ("large-v3" in model_size or "distil" in model_size) else _WHISPER_FILE_BASE
        download_from_hf(repo_id, local_dir=model_path, allow_patterns=files)
        return model_path
    else:
        repo_id = "XXXXRT/faster-whisper"
        model_path = "data/models/asr"
        files = _WHISPER_FILE_V3 if ("large-v3" in model_size or "distil" in model_size) else _WHISPER_FILE_BASE
        ms_files = [f"faster-whisper-{model_size}/{f}".replace("whisper-distil", "distil-whisper") for f in files]
        download_from_modelscope(repo_id, local_dir=model_path, allow_patterns=ms_files)
        return os.path.join(model_path, f"faster-whisper-{model_size}".replace("whisper-distil", "distil-whisper"))


def _resolve_whisper_hf(model_size: str) -> tuple[str, str]:
    if "distil" in model_size:
        if "3.5" in model_size:
            return "distil-whisper/distil-large-v3.5-ct2", "data/models/asr/faster-distil-whisper-large-v3.5"
        parts = model_size.split("-", maxsplit=1)
        repo_id = f"Systran/faster-{parts[0]}-whisper-{parts[1]}"
        return repo_id, f"data/models/asr/{repo_id.replace('Systran/', '').replace('distil-whisper/', '', 1)}"
    if model_size == "large-v3-turbo":
        return "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "data/models/asr/faster-whisper-large-v3-turbo"
    repo_id = f"Systran/faster-whisper-{model_size}"
    return repo_id, f"data/models/asr/{repo_id.replace('Systran/', '')}"
