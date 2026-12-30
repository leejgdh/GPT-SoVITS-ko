from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger

from BigVGAN.bigvgan import BigVGAN
from module.lora import attach_lora
from module.mel_processing import mel_spectrogram_torch
from module.models import Generator, SynthesizerTrnV3
from process_ckpt import load_sovits_new
from tools.model_versions import MODEL_VERSIONS, FlowMatching, MelFormat, Vocoder
from tools.utils.download import ensure_pretrained
from TTS_infer_pack.reference import Reference

_MEL_MIN = -12
_MEL_MAX = 2
_MEL_BANDS = 100
_OVERLAP_FRAMES = 12

Resample = Callable[[torch.Tensor, int, int, torch.device], torch.Tensor]
Crossfade = Callable[[list[torch.Tensor], int], torch.Tensor]


@dataclass(frozen=True)
class _EncodedReference:
    spectrogram: torch.Tensor
    speaker: torch.Tensor
    features: torch.Tensor
    mel: torch.Tensor

    @property
    def frames(self) -> int:
        return self.mel.shape[-1]


def load_flow_model(weights_path: str, checkpoint: dict, hps: dict, version: str, is_lora: bool, configs) -> SynthesizerTrnV3:
    hps["model"]["version"] = version
    model = SynthesizerTrnV3(
        configs.filter_length // 2 + 1,
        configs.segment_size // configs.hop_length,
        n_speakers=configs.n_speakers,
        **hps["model"],
    )
    if is_lora:
        base_path = ensure_pretrained(MODEL_VERSIONS[version].sovits)
        base_result = model.load_state_dict(load_sovits_new(base_path)["weight"], strict=False)
        logger.info("VITS 기본 가중치 로드: {} ({})", base_path, base_result)
        model.cfm = attach_lora(model.cfm, checkpoint["lora_rank"])
        lora_result = model.load_state_dict(checkpoint["weight"], strict=False)
        logger.info("LoRA 가중치 로드: {} (알 수 없는 key: {})", weights_path, lora_result.unexpected_keys)
        model.cfm = model.cfm.merge_and_unload()
    else:
        load_result = model.load_state_dict(checkpoint["weight"], strict=False)
        logger.info("VITS 가중치 로드: {} ({})", weights_path, load_result)

    model = model.to(configs.device).eval()
    return model.half() if configs.is_half and str(configs.device) != "cpu" else model


def _load_bigvgan(files: list[str]) -> torch.nn.Module:
    vocoder = BigVGAN.from_pretrained(str(Path(files[0]).parent), use_cuda_kernel=False)
    vocoder.remove_weight_norm()
    return vocoder


def _load_hifigan(files: list[str]) -> torch.nn.Module:
    vocoder = Generator(
        initial_channel=_MEL_BANDS,
        resblock="1",
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 6, 2, 2, 2],
        upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4],
        gin_channels=0,
        is_bias=True,
    )
    vocoder.remove_weight_norm()
    vocoder.load_state_dict(torch.load(files[0], map_location="cpu", weights_only=False))
    return vocoder


_VOCODER_LOADERS = {"bigvgan": _load_bigvgan, "hifigan": _load_hifigan}


def load_vocoder(spec: Vocoder, device, is_half: bool) -> torch.nn.Module:
    files = [ensure_pretrained(name) for name in spec.files]
    vocoder = _VOCODER_LOADERS[spec.kind](files).eval()
    logger.info("vocoder 로드 완료: {}", files)
    return (vocoder.half() if is_half else vocoder).to(device)


def _mel_of(audio: torch.Tensor, mel_format: MelFormat) -> torch.Tensor:
    mel = mel_spectrogram_torch(
        audio,
        n_fft=mel_format.window_length,
        win_size=mel_format.window_length,
        hop_size=mel_format.hop_length,
        num_mels=_MEL_BANDS,
        sampling_rate=mel_format.sampling_rate,
        fmin=0,
        fmax=None,
        center=False,
    )
    return (mel - _MEL_MIN) / (_MEL_MAX - _MEL_MIN) * 2 - 1


class FlowSynthesizer:
    def __init__(
        self, model: SynthesizerTrnV3, vocoder: torch.nn.Module, flow: FlowMatching,
        device, precision: torch.dtype, resample: Resample, crossfade: Crossfade,
    ):
        self._model = model
        self._vocoder = vocoder
        self._flow = flow
        self._device = device
        self._precision = precision
        self._resample = resample
        self._crossfade = crossfade

    def synthesize(
        self, reference: Reference, semantic_tokens: list[torch.Tensor], phones: list[torch.Tensor],
        *, speed: float, sample_steps: int | None, merged: bool,
    ) -> list[torch.Tensor]:
        steps = sample_steps or self._flow.sample_steps
        encoded = self._encode_reference(reference)
        features = [
            self._model.decode_encp(
                semantic[None, None], phone.unsqueeze(0).to(self._device), encoded.spectrogram, encoded.speaker, speed,
            )[0]
            for semantic, phone in zip(semantic_tokens, phones, strict=True)
        ]
        if merged and self._flow.carried_frames is None:
            return self._render_merged(encoded, features, steps)
        return [self._render(encoded, segment, steps) for segment in features]

    def _encode_reference(self, reference: Reference) -> _EncodedReference:
        mel_format = self._flow.vocoder.mel
        spectrogram = reference.timbre.spectrogram.to(dtype=self._precision, device=self._device)
        features, speaker = self._model.decode_encp(
            reference.style.semantic[None, None].to(self._device),
            torch.LongTensor(reference.prompt.features.phones).unsqueeze(0).to(self._device),
            spectrogram,
        )
        audio = reference.timbre.raw_audio.to(self._device).float()
        if audio.shape[0] == 2:
            audio = audio.mean(0).unsqueeze(0)
        if reference.timbre.raw_rate != mel_format.sampling_rate:
            audio = self._resample(audio, reference.timbre.raw_rate, mel_format.sampling_rate, self._device)
        mel = _mel_of(audio, mel_format)
        frames = min(mel.shape[-1], features.shape[-1])
        longest = self._flow.vocoder.reference_frames
        return _EncodedReference(
            spectrogram=spectrogram,
            speaker=speaker,
            features=features[..., :frames][..., -longest:],
            mel=mel[..., :frames][..., -longest:].to(self._precision),
        )

    def _generate(self, features: torch.Tensor, prompt: torch.Tensor, steps: int) -> torch.Tensor:
        mu = features.transpose(2, 1)
        return self._model.cfm.inference(
            mu, torch.LongTensor([mu.size(1)]).to(mu.device), prompt, steps, inference_cfg_rate=self._flow.guidance,
        )

    def _to_audio(self, mel: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self._vocoder((mel + 1) / 2 * (_MEL_MAX - _MEL_MIN) + _MEL_MIN)[0][0]

    def _render(self, reference: _EncodedReference, features: torch.Tensor, steps: int) -> torch.Tensor:
        chunk_frames = self._flow.vocoder.window_frames - reference.frames
        if self._flow.max_chunk_frames is not None:
            chunk_frames = min(chunk_frames, self._flow.max_chunk_frames)

        prompt_mel, prompt_features = reference.mel, reference.features
        chunks = []
        for target in features.split(chunk_frames, dim=-1):
            generated = self._generate(torch.cat([prompt_features, target], -1), prompt_mel, steps)
            chunks.append(generated[..., prompt_mel.shape[-1]:])
            prompt_mel = self._next_prompt(reference.mel, chunks[-1])
            prompt_features = self._next_prompt(reference.features, target)
        return self._to_audio(torch.cat(chunks, -1))

    def _next_prompt(self, reference: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        limit = reference.shape[-1] if self._flow.carried_frames is None else self._flow.carried_frames
        carried = min(limit, reference.shape[-1], previous.shape[-1])
        return torch.cat([reference[..., :reference.shape[-1] - carried], previous[..., -carried:]], -1)

    def _render_merged(
        self, reference: _EncodedReference, features: list[torch.Tensor], steps: int,
    ) -> list[torch.Tensor]:
        chunk_frames = self._flow.vocoder.window_frames - reference.frames
        merged = F.pad(torch.cat(features, -1), (_OVERLAP_FRAMES, 0))
        chunks = [
            merged[..., start:start + chunk_frames]
            for start in range(0, merged.shape[-1], chunk_frames - _OVERLAP_FRAMES)
        ]
        padding = chunk_frames - chunks[-1].shape[-1]
        chunks[-1] = F.pad(chunks[-1], (0, padding))
        batch = torch.cat([
            reference.features.expand(len(chunks), -1, -1), torch.cat(chunks, 0),
        ], -1)
        mel = self._generate(batch, reference.mel, steps)[..., -chunk_frames:]
        audio = self._to_audio(mel.transpose(0, 1).flatten(1).unsqueeze(0))

        upsample_rate = self._flow.vocoder.upsample_rate
        audio = self._crossfade(list(audio.split(chunk_frames * upsample_rate)), _OVERLAP_FRAMES * upsample_rate)
        audio = audio[_OVERLAP_FRAMES * upsample_rate:audio.shape[-1] - padding * upsample_rate]
        fragments = []
        for segment in features:
            samples = segment.shape[-1] * upsample_rate
            fragments.append(audio[:samples])
            audio = audio[samples:]
        return fragments
