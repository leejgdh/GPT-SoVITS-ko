from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tools.model_versions import MODEL_VERSIONS

Version = Literal[*MODEL_VERSIONS]
RefLang = Literal["ko", "en", "ja"]
Step = Literal["step1", "step2", "step3", "step4"]


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoParams(_Params):
    pass


class VersionParams(_Params):
    version: Version


class TrainParams(VersionParams):
    epochs: int | None = Field(None, gt=0)
    batch_size: int | None = Field(None, gt=0)


class InferParams(VersionParams):
    output_text: str = Field(min_length=1)
    ref_audio: str | None = None
    ref_text: str | None = None
    ref_lang: RefLang | None = None


class Step3Params(VersionParams):
    gpt_epochs: int | None = Field(None, gt=0)
    sovits_epochs: int | None = Field(None, gt=0)
    batch_size: int | None = Field(None, gt=0)


class PipelineParams(Step3Params, InferParams):
    skip: list[Step] = Field(default_factory=list)


@dataclass(frozen=True)
class JobKind:
    entry: tuple[str, ...]
    params: type[_Params]
    uses_gpu: bool = True
    serverless: bool = True
    voice_paths: frozenset[str] = frozenset()


def _main(
    command: str, params: type[_Params], voice_paths: frozenset[str] = frozenset(), *, uses_gpu: bool = True,
) -> JobKind:
    return JobKind(entry=("main.py", command), params=params, uses_gpu=uses_gpu, voice_paths=voice_paths)


_REF_AUDIO = frozenset({"ref_audio"})


KINDS: dict[str, JobKind] = {
    "pipeline": _main("pipeline", PipelineParams, _REF_AUDIO),
    "step1": _main("step1", NoParams),
    "step2": _main("step2", VersionParams),
    "step3": _main("step3", Step3Params),
    "step4": _main("step4", InferParams, _REF_AUDIO),
    "isolate": _main("isolate", NoParams),
    "slice": _main("slice", NoParams, uses_gpu=False),
    "asr": _main("asr", NoParams, uses_gpu=False),
    "classify": _main("classify", NoParams),
    "get-text": _main("get-text", VersionParams, uses_gpu=False),
    "get-bert": _main("get-bert", VersionParams),
    "get-hubert": _main("get-hubert", VersionParams),
    "get-sv": _main("get-sv", VersionParams),
    "get-semantic": _main("get-semantic", VersionParams),
    "train-gpt": _main("train-gpt", TrainParams),
    "train-sovits": _main("train-sovits", TrainParams),
    "vc-train": JobKind(
        entry=("tools/voice-checker/main.py", "train", "-c", "config.yaml"),
        params=NoParams,
        serverless=False,
    ),
}


def build_argv(kind: JobKind, voice_dir: str, params: _Params) -> list[str]:
    argv = [sys.executable, *kind.entry, "--voice-dir", voice_dir]
    if kind.serverless:
        argv.append("--no-server")
    for name in type(params).model_fields:
        value = getattr(params, name)
        if value is None or value == []:
            continue
        flag = "--" + name.replace("_", "-")
        if name in kind.voice_paths:
            value = os.path.join(voice_dir, value)
        if isinstance(value, list):
            argv += [flag, *value]
        else:
            argv += [flag, str(value)]
    return argv
