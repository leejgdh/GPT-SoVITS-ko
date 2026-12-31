from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

_GPT_V2 = "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
_GPT_V3 = "s1v3.ckpt"


@dataclass(frozen=True)
class MelFormat:
    sampling_rate: int
    window_length: int
    hop_length: int


@dataclass(frozen=True)
class Vocoder:
    kind: Literal["bigvgan", "hifigan"]
    files: tuple[str, ...]
    sampling_rate: int
    upsample_rate: int
    mel: MelFormat
    reference_frames: int
    window_frames: int


@dataclass(frozen=True)
class FlowMatching:
    vocoder: Vocoder
    sample_steps: int = 32
    guidance: float = 0.0
    noise_temperature: float = 1.0
    step_embedding: bool = True
    carried_frames: int | None = None
    max_chunk_frames: int | None = None
    lora_rank: int | None = None


@dataclass(frozen=True)
class ModelVersion:
    name: str
    gpt: str
    sovits: str
    sovits_digest: str
    train_config: str = "GPT_SoVITS/configs/s2.json"
    weight_header: bytes | None = None
    lora_header: bytes | None = None
    speaker_embedding: bool = False
    finetune_sovits: bool = True
    flow: FlowMatching | None = None

    @property
    def supports_style_voice(self) -> bool:
        return self.flow is None

    @property
    def supports_word_timestamps(self) -> bool:
        return self.flow is None


_MEL_24K = MelFormat(sampling_rate=24000, window_length=1024, hop_length=256)
_MEL_32K = MelFormat(sampling_rate=32000, window_length=1280, hop_length=320)

_BIGVGAN_24K = Vocoder(
    kind="bigvgan",
    files=(
        "models--nvidia--bigvgan_v2_24khz_100band_256x/config.json",
        "models--nvidia--bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt",
    ),
    sampling_rate=24000, upsample_rate=256, mel=_MEL_24K, reference_frames=468, window_frames=934,
)


def _hifigan_48k(weights: str) -> Vocoder:
    return Vocoder(
        kind="hifigan", files=(weights,),
        sampling_rate=48000, upsample_rate=480, mel=_MEL_32K, reference_frames=500, window_frames=1000,
    )


def _flow_v5(sample_steps: int, guidance: float) -> FlowMatching:
    return FlowMatching(
        vocoder=_hifigan_48k("gsv-v5-pretrained/vocoder.pth"),
        sample_steps=sample_steps, guidance=guidance, noise_temperature=0.875, step_embedding=False,
        carried_frames=32, max_chunk_frames=640, lora_rank=32,
    )


MODEL_VERSIONS: dict[str, ModelVersion] = {version.name: version for version in (
    ModelVersion(
        name="v2", gpt=_GPT_V2, sovits="gsv-v2final-pretrained/s2G2333k.pth",
        sovits_digest="6642b37f3dbb1f76882b69937c95a5f3",
    ),
    ModelVersion(
        name="v3", gpt=_GPT_V3, sovits="s2Gv3.pth",
        sovits_digest="43797be674a37c1c83ee81081941ed0f",
        weight_header=b"02", lora_header=b"03", flow=FlowMatching(vocoder=_BIGVGAN_24K),
    ),
    ModelVersion(
        name="v4", gpt=_GPT_V3, sovits="gsv-v4-pretrained/s2Gv4.pth",
        sovits_digest="4f26b9476d0c5033e04162c486074374",
        weight_header=b"F4", lora_header=b"04",
        flow=FlowMatching(vocoder=_hifigan_48k("gsv-v4-pretrained/vocoder.pth")),
    ),
    ModelVersion(
        name="v2Pro", gpt=_GPT_V3, sovits="v2Pro/s2Gv2Pro.pth",
        sovits_digest="c7e9fce2223f3db685cdfa1e6368728a",
        train_config="GPT_SoVITS/configs/s2v2Pro.json", weight_header=b"05", speaker_embedding=True,
    ),
    ModelVersion(
        name="v2ProPlus", gpt=_GPT_V3, sovits="v2Pro/s2Gv2ProPlus.pth",
        sovits_digest="66b313e39455b57ab1b0bc0b239c9d0a",
        train_config="GPT_SoVITS/configs/s2v2ProPlus.json", weight_header=b"06", speaker_embedding=True,
    ),
    ModelVersion(
        name="v5dev", gpt=_GPT_V3, sovits="gsv-v5-pretrained/s2Gv5dev.pth",
        sovits_digest="c4ce1f839a0d271e41963f9fb16ade76",
        lora_header=b"07", flow=_flow_v5(sample_steps=32, guidance=1.30),
    ),
    ModelVersion(
        name="v5turbo", gpt=_GPT_V3, sovits="gsv-v5-pretrained/s2Gv5turbo.pth",
        sovits_digest="6bc5cb2a195cc8ec22b2e723cd4d6f47",
        lora_header=b"08", finetune_sovits=False, flow=_flow_v5(sample_steps=4, guidance=0.0),
    ),
)}

FLOW_VERSIONS: dict[str, FlowMatching] = {
    name: version.flow for name, version in MODEL_VERSIONS.items() if version.flow is not None
}
SPEAKER_EMBEDDING_VERSIONS = frozenset(
    name for name, version in MODEL_VERSIONS.items() if version.speaker_embedding
)
