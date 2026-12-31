from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml
from loguru import logger

from src.atomic_file import atomic_write
from tools.model_versions import MODEL_VERSIONS
from tools.utils.download import pretrained_path

_VOICE_YAML = "voice.yaml"


@dataclass
class EmotionRef:
    ref_audio: str
    ref_text: str


@dataclass(frozen=True)
class WeightPair:
    gpt: str
    sovits: str


def base_sovits_path(version: str) -> str:
    return pretrained_path(MODEL_VERSIONS[version].sovits)


@dataclass
class VoiceProfile:
    name: str
    ref_lang: str = "ko"
    default_version: str = ""
    versions: dict[str, WeightPair] = field(default_factory=dict)
    emotions: dict[str, EmotionRef] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.default_version in self.versions

    def get_emotion(self, emotion: str | None = None) -> EmotionRef:
        if emotion and emotion in self.emotions:
            return self.emotions[emotion]
        if "default" in self.emotions:
            return self.emotions["default"]
        return next(iter(self.emotions.values()))

    @property
    def emotion_names(self) -> list[str]:
        return list(self.emotions.keys())

    @property
    def referenced_files(self) -> set[str]:
        gpt = [pair.gpt for pair in self.versions.values()]
        sovits = [pair.sovits for version, pair in self.versions.items() if pair.sovits != base_sovits_path(version)]
        ref_audio = [emotion.ref_audio for emotion in self.emotions.values()]
        return {os.path.abspath(path) for path in (*gpt, *sovits, *ref_audio)}

    def emotions_using(self, audio_path: str) -> list[str]:
        target = os.path.abspath(audio_path)
        return [name for name, emotion in self.emotions.items() if os.path.abspath(emotion.ref_audio) == target]


def _load_versions(voice_dir: str, entries: dict[str, dict[str, str]]) -> dict[str, WeightPair]:
    versions: dict[str, WeightPair] = {}
    for version, paths in entries.items():
        model = MODEL_VERSIONS.get(version)
        gpt, sovits = paths.get("gpt_weights"), paths.get("sovits_weights")
        if model is None or not gpt or (model.finetune_sovits and not sovits):
            logger.warning("voice.yaml 의 version '{}' 을(를) 쓸 수 없습니다: {}", version, voice_dir)
            continue
        versions[version] = WeightPair(
            gpt=os.path.join(voice_dir, gpt),
            sovits=os.path.join(voice_dir, sovits) if sovits else base_sovits_path(version),
        )
    return versions


def _version_entry(voice_dir: str, version: str, weights: WeightPair) -> dict[str, str]:
    entry = {"gpt_weights": os.path.relpath(weights.gpt, voice_dir)}
    if weights.sovits != base_sovits_path(version):
        entry["sovits_weights"] = os.path.relpath(weights.sovits, voice_dir)
    return entry


def load_voice_profile(voice_dir: str) -> VoiceProfile | None:
    yaml_path = os.path.join(voice_dir, _VOICE_YAML)
    if not os.path.isfile(yaml_path):
        return None

    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data:
        logger.warning("voice.yaml이 비어 있습니다: {}", yaml_path)
        return None

    if "name" not in data:
        logger.warning("voice.yaml에 name 키가 없습니다: {}", yaml_path)
        return None

    if "gpt_weights" in data:
        logger.warning("voice.yaml 의 가중치를 versions 아래로 옮겨야 합성할 수 있습니다: {}", yaml_path)

    emotions: dict[str, EmotionRef] = {}
    if "emotions" in data and isinstance(data["emotions"], dict):
        for emo_name, emo_data in data["emotions"].items():
            if isinstance(emo_data, dict) and "ref_audio" in emo_data:
                emotions[emo_name] = EmotionRef(
                    ref_audio=os.path.join(voice_dir, emo_data["ref_audio"]),
                    ref_text=emo_data.get("ref_text", ""),
                )
    elif "ref_audio" in data:
        emotions["default"] = EmotionRef(
            ref_audio=os.path.join(voice_dir, data["ref_audio"]),
            ref_text=data.get("ref_text", ""),
        )

    return VoiceProfile(
        name=data["name"],
        ref_lang=data.get("ref_lang", "ko"),
        default_version=data.get("default_version", ""),
        versions=_load_versions(voice_dir, data.get("versions") or {}),
        emotions=emotions,
    )


def scan_voices(voices_dir: str) -> dict[str, VoiceProfile]:
    profiles: dict[str, VoiceProfile] = {}

    if not os.path.isdir(voices_dir):
        logger.warning("voices 디렉토리가 존재하지 않습니다: {}", voices_dir)
        return profiles

    for entry in sorted(os.listdir(voices_dir)):
        entry_path = os.path.join(voices_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        profile = load_voice_profile(entry_path)
        if profile is not None:
            profiles[profile.name] = profile
            logger.debug("voice 로드: {} (versions={})", profile.name, list(profile.versions))

    logger.info("voice {} 개 로드 완료", len(profiles))
    return profiles


def save_voice_profile(voice_dir: str, profile: VoiceProfile) -> None:
    yaml_path = os.path.join(voice_dir, _VOICE_YAML)
    data = {
        "name": profile.name,
        "ref_lang": profile.ref_lang,
        "default_version": profile.default_version,
        "versions": {
            version: _version_entry(voice_dir, version, weights) for version, weights in profile.versions.items()
        },
        "emotions": {
            name: {"ref_audio": os.path.relpath(emotion.ref_audio, voice_dir), "ref_text": emotion.ref_text}
            for name, emotion in profile.emotions.items()
        },
    }
    with atomic_write(yaml_path) as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    logger.info("voice.yaml 저장: {}", yaml_path)
