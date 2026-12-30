from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from tools.utils.file_stamp import FileStamp
from TTS_infer_pack.TextPreprocessor import SegmentFeatures


@dataclass(frozen=True)
class StyleReference:
    source: FileStamp
    codec: str
    semantic: torch.Tensor


@dataclass(frozen=True)
class SpectrogramFormat:
    sampling_rate: int
    filter_length: int
    hop_length: int
    win_length: int
    with_speaker_audio: bool


@dataclass(frozen=True)
class TimbreReference:
    source: FileStamp
    format: SpectrogramFormat
    spectrogram: torch.Tensor
    speaker_audio: torch.Tensor | None
    raw_audio: torch.Tensor
    raw_rate: int


@dataclass(frozen=True)
class PromptKey:
    text: str
    language: str
    version: str
    bert: str | None


@dataclass(frozen=True)
class PromptText:
    key: PromptKey
    features: SegmentFeatures


@dataclass(frozen=True)
class Reference:
    style: StyleReference
    timbre: TimbreReference
    prompt: PromptText | None


def codec_fingerprint(vits_model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for module in (vits_model.ssl_proj, vits_model.quantizer):
        for tensor in module.state_dict().values():
            digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()
