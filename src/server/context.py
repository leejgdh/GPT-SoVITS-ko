from __future__ import annotations

import asyncio
import gc
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from _setup_paths import setup_gpt_sovits_paths
from src.config.voice import VoiceProfile, load_voice_profile, scan_voices
from src.exceptions import SynthesisError, SynthesisSuspendedError, VoiceLoadError, VoiceNotFoundError
from src.server.blocking import run_blocking
from src.voices.workspace import remove_voice

if TYPE_CHECKING:
    from src.config.config import Config

setup_gpt_sovits_paths()


@dataclass(frozen=True)
class VoiceSelection:
    voice: str
    style_voice: str


@dataclass(frozen=True)
class _WeightStamp:
    path: str
    modified_at: float

    @classmethod
    def of(cls, path: str) -> _WeightStamp:
        try:
            return cls(path, os.path.getmtime(path) if path else 0.0)
        except OSError:
            return cls(path, 0.0)


class ServiceContext:
    def __init__(self, config: Config) -> None:
        self.config = config
        self._tts_pipeline = None
        self._tts_config = None
        self._voices: dict[str, VoiceProfile] = {}
        self._selection: VoiceSelection | None = None
        self._loaded_gpt: _WeightStamp | None = None
        self._loaded_sovits: _WeightStamp | None = None
        self._synthesis_suspended = False
        self._lock = asyncio.Lock()
        self._last_used = time.monotonic()

    @classmethod
    def create(cls, config: Config) -> ServiceContext:
        ctx = cls(config)
        ctx._configure_tts()

        ctx._voices = scan_voices(config.voices_dir)

        if config.default_voice and ctx._tts_config is not None:
            profile = ctx._voices.get(config.default_voice)
            if profile and profile.available:
                ctx.switch_voice(VoiceSelection(config.default_voice, config.default_voice))
            elif profile and not profile.available:
                logger.info("기본 voice '{}' 학습 미완료 (available: false)", config.default_voice)
            else:
                logger.warning("기본 voice '{}' 를 찾을 수 없습니다", config.default_voice)

        if config.voice_checker is not None:
            logger.info("Voice Checker 활성화")

        return ctx

    def _configure_tts(self) -> None:
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS_Config
        from src.config.config import detect_device, detect_half

        tts_dict = dict(self.config.tts) if isinstance(self.config.tts, dict) else {}
        user_custom = dict(tts_dict.get("custom", {}))
        custom = {**TTS_Config.default_configs["v2Pro"], **user_custom}
        if "device" not in user_custom:
            custom["device"] = str(detect_device())
        if "is_half" not in user_custom:
            custom["is_half"] = detect_half()
        tts_dict["custom"] = custom

        try:
            self._tts_config = TTS_Config(tts_dict)
        except (FileNotFoundError, OSError) as e:
            logger.warning("TTS 설정 초기화 스킵 (모델 미설치): {}", e)
            logger.warning("TTS 합성 비활성 — 라벨링/검수 기능만 사용 가능")
            return
        logger.info(
            "TTS device={} is_half={} version={}",
            self._tts_config.device, self._tts_config.is_half, self._tts_config.version,
        )

    def _load_pipeline(self, gpt_weights: str, sovits_weights: str) -> None:
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS

        self._tts_config.t2s_weights_path = gpt_weights
        self._tts_config.vits_weights_path = sovits_weights
        self._tts_pipeline = TTS(self._tts_config)
        logger.info("TTS 파이프라인 로드 완료")

    @property
    def synthesis_suspended(self) -> bool:
        return self._synthesis_suspended

    def suspend_synthesis(self) -> None:
        self._synthesis_suspended = True

    def resume_synthesis(self) -> None:
        self._synthesis_suspended = False

    def release_models(self) -> None:
        if self._tts_pipeline is None:
            return
        self._tts_pipeline = None
        self._loaded_gpt = None
        self._loaded_sovits = None
        self._forget_selection()
        self._free_device_memory()
        logger.info("TTS 모델 unload 완료")

    def _forget_selection(self) -> None:
        from src.metrics import active_voice

        if self._selection is not None:
            active_voice.labels(voice=self._selection.voice).set(0)
        self._selection = None

    def _is_loaded(self, voice: VoiceProfile, style: VoiceProfile) -> bool:
        return (
            self._tts_pipeline is not None
            and _WeightStamp.of(style.gpt_weights) == self._loaded_gpt
            and _WeightStamp.of(voice.sovits_weights) == self._loaded_sovits
        )

    async def reload_voices(self) -> int:
        async with self._lock:
            return await run_blocking(self._rescan_voices)

    async def delete_voice(self, name: str) -> None:
        async with self._lock:
            await run_blocking(remove_voice, self.config.voices_dir, name)
            await run_blocking(self._rescan_voices)

    def _rescan_voices(self) -> int:
        fresh = scan_voices(self.config.voices_dir)
        current = self._selection
        if current is not None:
            voice, style = fresh.get(current.voice), fresh.get(current.style_voice)
            if voice is None or style is None or not self._is_loaded(voice, style):
                self._forget_selection()
        self._voices = fresh
        return len(fresh)

    async def unload_models(self) -> bool:
        async with self._lock:
            if self._tts_pipeline is None:
                return False
            await run_blocking(self.release_models)
            return True

    async def unload_if_idle(self, idle_seconds: float) -> bool:
        async with self._lock:
            if self._tts_pipeline is None or self.idle_seconds < idle_seconds:
                return False
            await run_blocking(self.release_models)
            return True

    @property
    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used

    @staticmethod
    def _free_device_memory() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            logger.debug("CUDA empty_cache skip ({}): {}", type(e).__name__, e)

    @property
    def tts(self):
        return self._tts_pipeline

    @property
    def tts_config(self):
        return self._tts_config

    @property
    def voices(self) -> dict[str, VoiceProfile]:
        return self._voices

    @property
    def current_selection(self) -> VoiceSelection | None:
        return self._selection

    @property
    def lock(self) -> asyncio.Lock:
        return self._lock

    def warmup(self) -> None:
        if self._tts_pipeline is None or self._selection is None:
            logger.warning("워밍업 스킵: 로드된 voice 없음")
            return

        profile = self._voices[self._selection.style_voice]
        emo = profile.get_emotion("default")
        warmup_text = {"ko": "안녕", "ja": "テスト", "en": "hello"}

        req = {
            "text": warmup_text.get(profile.ref_lang, "hello"),
            "text_lang": profile.ref_lang,
            "ref_audio_path": emo.ref_audio,
            "prompt_text": emo.ref_text,
            "prompt_lang": profile.ref_lang,
            "parallel_infer": True,
            "split_bucket": False,
            "text_split_method": "cut5",
        }

        try:
            for _ in self.synthesize(self._selection, req):
                pass
            logger.info("CUDA 워밍업 완료")
        except Exception as e:
            logger.warning("CUDA 워밍업 실패: {}", e)

    def switch_voice(self, selection: VoiceSelection) -> None:
        from src.metrics import active_voice, voice_switch_total

        if self._synthesis_suspended:
            raise SynthesisSuspendedError("학습 작업이 GPU 를 쓰고 있어 합성할 수 없습니다")
        self._last_used = time.monotonic()

        voice = self._require_profile(selection.voice)
        style = self._require_profile(selection.style_voice)
        if selection == self._selection and self._is_loaded(voice, style):
            logger.debug("이미 로드되어 있습니다: {}", selection)
            return

        logger.info("voice 전환: {} → {} (version={})", self._selection, selection, voice.version)
        self._forget_selection()
        try:
            self._load_weights(_WeightStamp.of(style.gpt_weights), _WeightStamp.of(voice.sovits_weights))
        except Exception as exc:
            raise VoiceLoadError(f"{selection} 의 가중치를 올리지 못했습니다") from exc
        finally:
            self._free_device_memory()

        active_voice.labels(voice=selection.voice).set(1)
        voice_switch_total.labels(voice=selection.voice).inc()
        self._selection = selection
        logger.info("voice 로드 완료: {}", selection)

    def _require_profile(self, name: str) -> VoiceProfile:
        profile = self.get_voice_profile(name)
        if profile is None:
            raise VoiceNotFoundError(f"voice '{name}' 이(가) 등록되어 있지 않습니다")
        return profile

    def _load_weights(self, gpt: _WeightStamp, sovits: _WeightStamp) -> None:
        if self._tts_pipeline is None:
            self._load_pipeline(gpt.path, sovits.path)
            self._loaded_gpt, self._loaded_sovits = gpt, sovits
            return
        if gpt != self._loaded_gpt:
            self._loaded_gpt = None
            self._tts_pipeline.init_t2s_weights(gpt.path)
            self._loaded_gpt = gpt
        if sovits != self._loaded_sovits:
            self._loaded_sovits = None
            self._tts_pipeline.init_vits_weights(sovits.path)
            self._loaded_sovits = sovits

    def synthesize(self, selection: VoiceSelection, req: dict) -> Iterator[tuple[int, np.ndarray]]:
        self.switch_voice(selection)
        silence: tuple[int, np.ndarray] | None = None
        try:
            for sample_rate, audio in self._tts_pipeline.synthesize(req):
                if silence is not None:
                    yield silence
                    silence = None
                if audio.any():
                    yield sample_rate, audio
                else:
                    silence = (sample_rate, audio)
        except Exception as exc:
            self._drop_unrecovered_pipeline()
            raise SynthesisError(f"{selection} 합성에 실패했습니다") from exc
        if silence is not None:
            yield silence

    def _drop_unrecovered_pipeline(self) -> None:
        if self._tts_pipeline.t2s_model is None or self._tts_pipeline.vits_model is None:
            logger.warning("엔진이 모델을 되살리지 못해 내립니다. 다음 합성에서 다시 올립니다")
            self.release_models()

    def get_voice_profile(self, name: str) -> VoiceProfile | None:
        if name not in self._voices:
            return None
        saved = load_voice_profile(os.path.join(self.config.voices_dir, name))
        if saved is not None and saved.name == name:
            self._voices[name] = saved
        return self._voices[name]

    def close(self) -> None:
        if self._tts_pipeline is not None:
            self._tts_pipeline.stop()
            logger.info("TTS 파이프라인 종료")
