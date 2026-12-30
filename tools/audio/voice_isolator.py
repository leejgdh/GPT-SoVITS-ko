from __future__ import annotations

import numpy as np
import torch
from inworld.voice_isolation import VoiceIsolator as _Engine

from tools.utils.download import ensure_file

_MODEL_PATH = "data/models/voice_isolator/denoiser.safetensors"
_HF_REPO = "inworld/voice-isolator-v1.5"
_HF_FILENAME = "denoiser.safetensors"
_HF_REVISION = "14391577db79d697cd9128bf04d0cb8ce511c2b9"


class VoiceIsolator:
    def __init__(self, policy: str) -> None:
        model_path = ensure_file(_MODEL_PATH, _HF_REPO, _HF_FILENAME, revision=_HF_REVISION)
        self._engine = _Engine(model_path, policy=policy)

    @property
    def sample_rate(self) -> int:
        return self._engine.sample_rate

    def isolate(self, audio: np.ndarray) -> np.ndarray:
        voice = self._engine.isolate(torch.from_numpy(audio.copy()), self.sample_rate)
        return voice.float().cpu().numpy().squeeze()
