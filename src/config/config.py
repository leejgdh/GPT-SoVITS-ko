from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Any

import torch
import yaml
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from src.config.voice import load_voice_profile
from src.exceptions import ConfigError

_ENV_RE = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::-([^}]*))?\}")


def _replace(m: re.Match[str]) -> str:
    var, default = m.group(1), m.group(2)
    if default is not None:
        raise ConfigError(
            f"{var} 에 기본값이 붙어 있습니다 — 기본값은 코드에 두지 않고 "
            f"`.env` 에 값을 넣습니다 (config.yaml 에서 `:-` 를 지워야 합니다)",
        )
    env_val = os.environ.get(var)
    if env_val is None:
        raise ConfigError(
            f"환경변수 {var} 가 없습니다 — 프로젝트 루트 `.env` 에 값을 넣어야 합니다 "
            f"(컨테이너 실행은 compose 의 environment 가 주입)",
        )
    return env_val


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


class ServiceConfig(BaseModel):
    host: str
    port: int


class VCAudioConfig(BaseModel):
    sample_rate: int
    n_mels: int
    n_fft: int
    hop_length: int
    target_length: int


class VCTrainingConfig(BaseModel):
    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    val_ratio: float = Field(ge=0.0, lt=1.0)
    early_stop_patience: int = Field(ge=0)
    seed: int


class VCAugmentationConfig(BaseModel):
    enabled: bool
    time_mask_param: int = Field(ge=0)
    freq_mask_param: int = Field(ge=0)
    noise_std: float = Field(ge=0.0)
    minority_oversample: int = Field(ge=0)


class VCInferenceConfig(BaseModel):
    model_path: str
    threshold: float = Field(ge=0.0, le=1.0)


class VoiceCheckerConfig(BaseModel):
    audio: VCAudioConfig
    training: VCTrainingConfig
    augmentation: VCAugmentationConfig
    inference: VCInferenceConfig


class Config(BaseModel):
    service: ServiceConfig
    tts: dict = Field(default_factory=dict)
    voices_dir: str
    jobs_dir: str
    default_voice: str | None
    model_idle_unload_seconds: int = Field(ge=0)
    log_level: str
    voice_checker: VoiceCheckerConfig | None = None


def find_latest_weight(directory: str, pattern: str) -> str | None:
    files = glob.glob(os.path.join(directory, pattern))
    return max(files, key=os.path.getmtime) if files else None


def _resolve_voice_dir(custom: dict) -> None:
    voice_dir = custom.pop("voice_dir", None)
    if voice_dir is None:
        return

    profile = load_voice_profile(voice_dir)
    if profile is None or not profile.available:
        logger.warning("합성에 쓸 가중치가 등록되지 않은 voice 입니다: {}", voice_dir)
        return

    for key, path in (("t2s_weights_path", profile.gpt_weights), ("vits_weights_path", profile.sovits_weights)):
        if key not in custom:
            custom[key] = path
            logger.info("{} 를 voice.yaml 에서 가져왔습니다: {}", key, path)


def load_config(path: Path) -> Config:
    if not path.exists():
        raise ConfigError(f"설정 파일 없음: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    try:
        cfg = Config.model_validate(_expand_env(data))
    except ValidationError as e:
        raise ConfigError(f"설정 검증 실패: {e}") from e

    custom = cfg.tts.get("custom")
    if isinstance(custom, dict):
        _resolve_voice_dir(custom)

    return cfg


pretrained_sovits_name: dict[str, str] = {
    "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    "v3": "GPT_SoVITS/pretrained_models/s2Gv3.pth",
    "v4": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
    "v2Pro": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
    "v2ProPlus": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
}

pretrained_gpt_name: dict[str, str] = {
    "v2": (
        "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained"
        "/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
    ),
    "v3": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "v4": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "v2Pro": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "v2ProPlus": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
}


def get_device_dtype_sm(idx: int) -> tuple[torch.device, torch.dtype, float, float]:
    cpu = torch.device("cpu")
    cuda = torch.device(f"cuda:{idx}")
    if not torch.cuda.is_available():
        return cpu, torch.float32, 0.0, 0.0
    capability = torch.cuda.get_device_capability(idx)
    name = torch.cuda.get_device_name(idx)
    mem_bytes = torch.cuda.get_device_properties(idx).total_memory
    mem_gb = mem_bytes / (1024**3) + 0.4
    major, minor = capability
    sm_version = major + minor / 10.0
    is_16_series = bool(re.search(r"16\d{2}", name)) and sm_version == 7.5
    if sm_version < 5.3:
        return cpu, torch.float32, 0.0, 0.0
    if sm_version == 6.1 or is_16_series:
        return cuda, torch.float32, sm_version, mem_gb
    if sm_version > 6.1:
        return cuda, torch.float16, sm_version, mem_gb
    return cpu, torch.float32, 0.0, 0.0


def detect_device() -> torch.device:
    gpu_count = torch.cuda.device_count()
    results = [get_device_dtype_sm(i) for i in range(max(gpu_count, 1))]
    best = max(results, key=lambda x: (x[2], x[3]))
    return best[0]


def detect_half() -> bool:
    gpu_count = torch.cuda.device_count()
    results = [get_device_dtype_sm(i) for i in range(max(gpu_count, 1))]
    return any(dtype == torch.float16 for _, dtype, _, _ in results)
