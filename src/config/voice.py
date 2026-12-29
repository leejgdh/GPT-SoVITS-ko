from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml
from loguru import logger

_VOICE_YAML = "voice.yaml"


@dataclass
class EmotionRef:
    ref_audio: str
    ref_text: str


@dataclass
class VoiceProfile:
    name: str
    version: str = ""
    ref_lang: str = "ko"
    gpt_weights: str = ""
    sovits_weights: str = ""
    available: bool = False
    emotions: dict[str, EmotionRef] = field(default_factory=dict)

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
        paths = [self.gpt_weights, self.sovits_weights, *(e.ref_audio for e in self.emotions.values())]
        return {os.path.abspath(path) for path in paths if path}

    def emotions_using(self, audio_path: str) -> list[str]:
        target = os.path.abspath(audio_path)
        return [name for name, emotion in self.emotions.items() if os.path.abspath(emotion.ref_audio) == target]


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

    available = data.get("available", False)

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
        version=data.get("version", ""),
        ref_lang=data.get("ref_lang", "ko"),
        gpt_weights=os.path.join(voice_dir, data["gpt_weights"]) if data.get("gpt_weights") else "",
        sovits_weights=os.path.join(voice_dir, data["sovits_weights"]) if data.get("sovits_weights") else "",
        available=available,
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
            logger.debug("voice 로드: {} (version={})", profile.name, profile.version)

    logger.info("voice {} 개 로드 완료", len(profiles))
    return profiles


def _relative_to(voice_dir: str, path: str) -> str:
    return os.path.relpath(path, voice_dir) if path else ""


def save_voice_profile(voice_dir: str, profile: VoiceProfile) -> None:
    yaml_path = os.path.join(voice_dir, _VOICE_YAML)
    data = {
        "name": profile.name,
        "version": profile.version,
        "ref_lang": profile.ref_lang,
        "gpt_weights": _relative_to(voice_dir, profile.gpt_weights),
        "sovits_weights": _relative_to(voice_dir, profile.sovits_weights),
        "available": profile.available,
        "emotions": {
            name: {"ref_audio": _relative_to(voice_dir, emotion.ref_audio), "ref_text": emotion.ref_text}
            for name, emotion in profile.emotions.items()
        },
    }
    pending_path = f"{yaml_path}.tmp"
    with open(pending_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    os.replace(pending_path, yaml_path)
    logger.info("voice.yaml 저장: {}", yaml_path)
