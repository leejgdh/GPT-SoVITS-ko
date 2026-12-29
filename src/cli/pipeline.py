from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
from loguru import logger

from src.cli.logger import LOG_DIR, setup_logger
from src.config.voice import EmotionRef, VoiceProfile, load_voice_profile
from src.exceptions import CleanupError
from src.voices.cleanup import execute_cleanup, human_size, plan_cleanup
from src.voices.weights import WeightPair, activate_weights, find_trained_weights, move_active_out_of_training
from src.voices.workspace import ensure_voice_yaml


_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])

_SOVITS_TRAIN_SCRIPT = {
    "v2": "scripts/training/s2_train_vits.py",
    "v2Pro": "scripts/training/s2_train_vits.py",
    "v2ProPlus": "scripts/training/s2_train_vits.py",
    "v3": "scripts/training/s2_train_cfm.py",
    "v4": "scripts/training/s2_train_cfm.py",
}

_SV_VERSIONS = {"v2Pro", "v2ProPlus"}
_KOREAN_BERT = "klue-roberta-large"


def _run(cmd: list[str], label: str) -> None:
    logger.info(">>> {} 시작", label)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=_PROJECT_ROOT)
    elapsed = time.time() - t0
    if result.returncode != 0:
        logger.error("<<< {} 실패 (exit={})", label, result.returncode)
        sys.exit(result.returncode)
    logger.info("<<< {} 완료 ({:.0f}초)", label, elapsed)


def _find_ref_audio(voice_dir: str) -> str | None:
    vocal_dir = os.path.join(voice_dir, "step1", "03_vocal")
    if not os.path.isdir(vocal_dir):
        return None
    for f in sorted(os.listdir(vocal_dir)):
        if f.endswith((".wav", ".flac", ".mp3")):
            return os.path.join(vocal_dir, f)
    return None


def _find_ref_text(voice_dir: str, ref_audio: str) -> str | None:
    asr_dir = os.path.join(voice_dir, "step1", "04_asr")
    if not os.path.isdir(asr_dir):
        return None
    for list_file in glob.glob(os.path.join(asr_dir, "*.list")):
        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if (
                    len(parts) >= 4
                    and os.path.basename(parts[0]) == os.path.basename(ref_audio)
                ):
                    return parts[3]
    return None


@dataclass(frozen=True)
class _Reference:
    audio: str
    text: str
    lang: str


def _find_reference(
    voice_dir: str, registered: VoiceProfile, ref_audio: str | None, ref_text: str | None, ref_lang: str,
) -> _Reference:
    default = registered.emotions.get("default")
    if ref_audio is None and ref_text is None and default is not None and os.path.isfile(default.ref_audio):
        return _Reference(audio=default.ref_audio, text=default.ref_text, lang=registered.ref_lang)

    audio = ref_audio or _find_ref_audio(voice_dir)
    if audio is None:
        logger.error("참조 오디오를 찾을 수 없습니다. --ref-audio를 지정하세요.")
        sys.exit(1)
    text = ref_text or _find_ref_text(voice_dir, audio)
    if text is None:
        logger.error("참조 텍스트를 찾을 수 없습니다. --ref-text를 지정하세요.")
        sys.exit(1)
    return _Reference(audio=audio, text=text, lang=ref_lang)


def _require_audible(path: str) -> None:
    if not os.path.isfile(path):
        logger.error("검증 합성 결과가 없습니다: {}", path)
        sys.exit(1)
    samples, _ = sf.read(path, dtype="int16")
    if not samples.any():
        logger.error("검증 합성 결과가 무음입니다. 합성에 실패한 가중치는 등록하지 않습니다: {}", path)
        sys.exit(1)


def _trained_profile(
    voice_dir: str, version: str, registered: VoiceProfile, weights: WeightPair, reference: _Reference,
) -> VoiceProfile:
    emotions = dict(registered.emotions)
    default = emotions.get("default")
    if default is None or not os.path.isfile(default.ref_audio):
        emotions["default"] = EmotionRef(ref_audio=reference.audio, ref_text=reference.text)
    return VoiceProfile(
        name=os.path.basename(os.path.abspath(voice_dir)),
        version=version,
        ref_lang=registered.ref_lang if registered.emotions else reference.lang,
        gpt_weights=weights.gpt,
        sovits_weights=weights.sovits,
        available=True,
        emotions=emotions,
    )


def _clean_step_dir(voice_dir: str, step: str, version: str, label: str) -> None:
    step_dir = os.path.join(voice_dir, step, version)
    if os.path.exists(step_dir):
        logger.info("기존 {} 결과 삭제: {}", label, step_dir)
        shutil.rmtree(step_dir)


def run_denoise(voice_dir: str) -> None:
    _run([sys.executable, "scripts/data_preparation/denoise.py",
          "--voice-dir", voice_dir], "denoise")


def run_slice(voice_dir: str) -> None:
    _run([sys.executable, "scripts/data_preparation/slice_audio.py",
          "--voice-dir", voice_dir], "slice")


def run_uvr5(voice_dir: str) -> None:
    _run([sys.executable, "scripts/data_preparation/uvr5_separate.py",
          "--voice-dir", voice_dir], "uvr5")


def run_asr(voice_dir: str) -> None:
    _run([sys.executable, "scripts/data_preparation/asr_whisper.py",
          "--voice-dir", voice_dir], "asr")


def run_classify(voice_dir: str, config_path: str = "config.yaml") -> None:
    from src.config.config import load_config

    config = load_config(Path(config_path))
    if config.voice_checker is None:
        logger.info("voice_checker 미설정 — classify 건너뜀")
        return

    model_path = config.voice_checker.inference.model_path
    if not Path(model_path).exists():
        logger.warning("Voice Checker 모델 없음: {} — classify 건너뜀", model_path)
        return

    vc_root = os.path.join(_PROJECT_ROOT, "tools", "voice-checker")
    if vc_root not in sys.path:
        sys.path.insert(0, vc_root)
    from vc.predictor import VoiceQualityPredictor

    predictor = VoiceQualityPredictor(model_path, config.voice_checker)

    asr_dir = os.path.join(voice_dir, "step1", "04_asr")
    list_files = glob.glob(os.path.join(asr_dir, "*.list"))
    if not list_files:
        logger.error("ASR 라벨 파일이 없습니다: {}", asr_dir)
        sys.exit(1)

    for list_file in list_files:
        with open(list_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        updated = 0
        output = []
        for line in lines:
            parts = line.strip().split("|")
            if len(parts) < 5:
                output.append(line.rstrip())
                continue

            audio_path, category, lang, text, state = parts[0], parts[1], parts[2], parts[3], parts[4]

            if state != "pending":
                output.append(line.rstrip())
                continue

            is_good, confidence = predictor.predict(audio_path)
            if is_good:
                new_state = "approved"
            else:
                new_state = "rejected"
            output.append(f"{audio_path}|{category}|{lang}|{text}|{new_state}")
            updated += 1
            logger.debug("{} -> {} (confidence={:.3f})", os.path.basename(audio_path), new_state, confidence)

        with open(list_file, "w", encoding="utf-8") as f:
            f.write("\n".join(output) + "\n")

        logger.info("{}: {} 건 재분류 완료", os.path.basename(list_file), updated)


def run_get_text(voice_dir: str, version: str) -> None:
    _run([sys.executable, "scripts/preprocessing/get_text.py",
          "--voice-dir", voice_dir, "--version", version], "get-text")


def run_get_bert(voice_dir: str, version: str) -> None:
    _run([sys.executable, "scripts/preprocessing/get_bert.py",
          "--voice-dir", voice_dir, "--version", version, "--bert", _KOREAN_BERT], "get-bert")


def _require_bert_features(voice_dir: str, version: str) -> None:
    if os.path.isdir(os.path.join(voice_dir, "step2", version, "05_bert")):
        return
    logger.error("BERT 특징이 없습니다. get-text 와 get-bert 를 먼저 실행하세요: {} (version={})", voice_dir, version)
    sys.exit(1)


def run_get_hubert(voice_dir: str, version: str) -> None:
    _run([sys.executable, "scripts/preprocessing/get_hubert_wav32k.py",
          "--voice-dir", voice_dir, "--version", version], "get-hubert")


def run_get_sv(voice_dir: str, version: str) -> None:
    _run([sys.executable, "scripts/preprocessing/get_sv.py",
          "--voice-dir", voice_dir, "--version", version], "get-sv")


def run_get_semantic(voice_dir: str, version: str) -> None:
    _run([sys.executable, "scripts/preprocessing/get_semantic.py",
          "--voice-dir", voice_dir, "--version", version], "get-semantic")


def run_train_gpt(
    voice_dir: str, version: str,
    epochs: int | None = None, batch_size: int | None = None,
) -> None:
    cmd = [sys.executable, "scripts/training/s1_train.py",
           "--voice-dir", voice_dir, "--version", version, "--bert", _KOREAN_BERT]
    if epochs is not None:
        cmd += ["--epochs", str(epochs)]
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]
    _run(cmd, "GPT train")


def run_train_sovits(
    voice_dir: str, version: str,
    epochs: int | None = None, batch_size: int | None = None,
) -> None:
    sovits_script = _SOVITS_TRAIN_SCRIPT[version]
    cmd = [sys.executable, sovits_script,
           "--voice-dir", voice_dir, "--version", version]
    if epochs is not None:
        cmd += ["--epochs", str(epochs)]
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]
    _run(cmd, "SoVITS train")


def run_step1(voice_dir: str, config_path: str = "config.yaml") -> None:
    ensure_voice_yaml(voice_dir)
    run_denoise(voice_dir)
    run_slice(voice_dir)
    run_uvr5(voice_dir)
    run_asr(voice_dir)
    run_classify(voice_dir, config_path)


def run_step2(voice_dir: str, version: str) -> None:
    _clean_step_dir(voice_dir, "step2", version, "전처리")
    run_get_text(voice_dir, version)
    run_get_bert(voice_dir, version)
    run_get_hubert(voice_dir, version)
    if version in _SV_VERSIONS:
        run_get_sv(voice_dir, version)
    run_get_semantic(voice_dir, version)


def run_step3(
    voice_dir: str, version: str,
    epochs: int | None = None, batch_size: int | None = None,
) -> None:
    _require_bert_features(voice_dir, version)
    move_active_out_of_training(voice_dir, version)
    _clean_step_dir(voice_dir, "step3", version, "학습")
    run_train_gpt(voice_dir, version, epochs, batch_size)
    run_train_sovits(voice_dir, version, epochs, batch_size)


def run_step4(
    voice_dir: str, version: str, output_text: str,
    ref_audio: str | None = None, ref_text: str | None = None,
    ref_lang: str = "ko",
) -> None:
    weights = find_trained_weights(voice_dir, version)
    if weights is None:
        logger.error("학습된 가중치를 찾을 수 없습니다: {} (version={})", voice_dir, version)
        sys.exit(1)
    registered = load_voice_profile(voice_dir) or VoiceProfile(name="")
    reference = _find_reference(voice_dir, registered, ref_audio, ref_text, ref_lang)

    _clean_step_dir(voice_dir, "step4", version, "추론")
    output = os.path.join(voice_dir, "step4", version, "output.wav")
    _run([sys.executable, "scripts/inference/inference_cli.py",
          "--version", version,
          "--gpt-weights", weights.gpt,
          "--sovits-weights", weights.sovits,
          "--ref-audio", reference.audio,
          "--ref-text", reference.text,
          "--ref-lang", reference.lang,
          "--text", output_text,
          "--output", output],
         "Step4 inference")
    _require_audible(output)

    activate_weights(voice_dir, _trained_profile(voice_dir, version, registered, weights, reference))


def _log_step(name: str, args: argparse.Namespace):
    setup_logger(name, level="DEBUG" if args.verbose else "INFO")


def cmd_denoise(args: argparse.Namespace) -> None:
    _log_step("denoise", args)
    run_denoise(args.voice_dir)


def cmd_slice(args: argparse.Namespace) -> None:
    _log_step("slice", args)
    run_slice(args.voice_dir)


def cmd_uvr5(args: argparse.Namespace) -> None:
    _log_step("uvr5", args)
    run_uvr5(args.voice_dir)


def cmd_asr(args: argparse.Namespace) -> None:
    _log_step("asr", args)
    run_asr(args.voice_dir)


def cmd_classify(args: argparse.Namespace) -> None:
    _log_step("classify", args)
    run_classify(args.voice_dir, args.config)


def cmd_get_text(args: argparse.Namespace) -> None:
    _log_step("get-text", args)
    run_get_text(args.voice_dir, args.version)


def cmd_get_bert(args: argparse.Namespace) -> None:
    _log_step("get-bert", args)
    run_get_bert(args.voice_dir, args.version)


def cmd_get_hubert(args: argparse.Namespace) -> None:
    _log_step("get-hubert", args)
    run_get_hubert(args.voice_dir, args.version)


def cmd_get_sv(args: argparse.Namespace) -> None:
    _log_step("get-sv", args)
    run_get_sv(args.voice_dir, args.version)


def cmd_get_semantic(args: argparse.Namespace) -> None:
    _log_step("get-semantic", args)
    run_get_semantic(args.voice_dir, args.version)


def cmd_train_gpt(args: argparse.Namespace) -> None:
    _log_step("train-gpt", args)
    _require_bert_features(args.voice_dir, args.version)
    move_active_out_of_training(args.voice_dir, args.version)
    run_train_gpt(args.voice_dir, args.version, args.epochs, args.batch_size)


def cmd_train_sovits(args: argparse.Namespace) -> None:
    _log_step("train-sovits", args)
    move_active_out_of_training(args.voice_dir, args.version)
    run_train_sovits(args.voice_dir, args.version, args.epochs, args.batch_size)


def cmd_step1(args: argparse.Namespace) -> None:
    setup_logger("step1", level="DEBUG" if args.verbose else "INFO")
    logger.info("=== Step 1 시작: {} ===", args.voice_dir)
    t0 = time.time()
    run_step1(args.voice_dir, args.config)
    logger.info("=== Step 1 완료 ({:.0f}초) ===", time.time() - t0)
    logger.info(
        "[다음 단계]\n"
        "  (선택) ASR 라벨 검수: http://localhost:9880/review\n"
        "  바로 진행: python main.py step2 --voice-dir {}",
        args.voice_dir,
    )


def cmd_step2(args: argparse.Namespace) -> None:
    setup_logger("step2", level="DEBUG" if args.verbose else "INFO")
    logger.info("=== Step 2 시작: {} (version={}) ===", args.voice_dir, args.version)
    t0 = time.time()
    run_step2(args.voice_dir, args.version)
    logger.info("=== Step 2 완료 ({:.0f}초) ===", time.time() - t0)
    logger.info(
        "[다음 단계] python main.py step3 --voice-dir {} --version {}",
        args.voice_dir, args.version,
    )


def cmd_step3(args: argparse.Namespace) -> None:
    setup_logger("step3", level="DEBUG" if args.verbose else "INFO")
    logger.info("=== Step 3 시작: {} (version={}) ===", args.voice_dir, args.version)
    t0 = time.time()
    run_step3(args.voice_dir, args.version, args.epochs, args.batch_size)
    logger.info("=== Step 3 완료 ({:.0f}초) ===", time.time() - t0)
    logger.info(
        "[다음 단계] python main.py step4 --voice-dir {} --version {} --output-text '합성할 텍스트'",
        args.voice_dir, args.version,
    )


def cmd_step4(args: argparse.Namespace) -> None:
    setup_logger("step4", level="DEBUG" if args.verbose else "INFO")
    logger.info("=== Step 4 시작: {} (version={}) ===", args.voice_dir, args.version)
    t0 = time.time()
    run_step4(
        args.voice_dir, args.version, args.output_text,
        args.ref_audio, args.ref_text, args.ref_lang,
    )
    voice_name = os.path.basename(os.path.abspath(args.voice_dir))
    logger.info("=== Step 4 완료 ({:.0f}초) ===", time.time() - t0)
    logger.info(
        "[완료] voice.yaml이 생성되었습니다.\n"
        "  합성 테스트: curl -X POST http://localhost:9880/v1/audio/speech -H 'Content-Type: application/json' "
        "-d '{{\"model\": \"gpt-sovits\", \"voice\": \"{}\", \"input\": \"테스트\", \"text_lang\": \"ko\"}}' --output test.wav\n"
        "  음질 확인 후 학습 산출물 정리 (선택):\n"
        "    python main.py cleanup-voice --voice-dir {} --dry-run    # 삭제 대상 미리보기\n"
        "    python main.py cleanup-voice --voice-dir {}              # 실제 정리",
        voice_name, args.voice_dir, args.voice_dir,
    )


def cmd_cleanup_voice(args: argparse.Namespace) -> None:
    setup_logger("cleanup-voice", level="DEBUG" if args.verbose else "INFO")
    logger.info("=== Cleanup 시작: {} ===", args.voice_dir)
    t0 = time.time()
    try:
        plan = plan_cleanup(args.voice_dir, keep_raw=args.keep_raw, keep_asr=args.keep_asr)
    except CleanupError as exc:
        logger.error("{}", exc)
        sys.exit(1)

    logger.info("보존 대상 ({} 개):", len(plan.preserve))
    for path in plan.preserve:
        logger.info("  · {}{}", path, "" if os.path.exists(path) else " (MISSING)")
    logger.info("삭제 대상 ({} 개, 총 {}):", len(plan.targets), human_size(plan.total_bytes))
    for target in plan.targets:
        logger.info("  · {} ({})", target.path, human_size(target.bytes))

    if args.dry_run:
        logger.info("--dry-run — 실제 삭제는 수행하지 않습니다")
    elif not plan.targets:
        logger.info("삭제 대상 없음 — 이미 깨끗합니다")
    else:
        execute_cleanup(args.voice_dir, plan)
    logger.info("=== Cleanup 완료 ({:.0f}초) ===", time.time() - t0)


def cmd_pipeline(args: argparse.Namespace) -> None:
    setup_logger("pipeline", level="DEBUG" if args.verbose else "INFO")

    voice_dir = args.voice_dir
    version = args.version
    skip = set(args.skip or [])

    total_start = time.time()
    logger.info("=== 파이프라인 시작: {} (version={}) ===", voice_dir, version)

    if "step1" not in skip:
        run_step1(voice_dir, args.config)
    if "step2" not in skip:
        run_step2(voice_dir, version)
    if "step3" not in skip:
        run_step3(voice_dir, version, args.epochs, args.batch_size)
    if "step4" not in skip:
        run_step4(
            voice_dir, version, args.output_text,
            args.ref_audio, args.ref_text, args.ref_lang,
        )

    total_elapsed = time.time() - total_start
    logger.info("=== 파이프라인 완료 ({:.0f}초) ===", total_elapsed)
    logger.info(
        "[안내] 음질 확인 후 학습 산출물 정리 가능:\n"
        "  python main.py cleanup-voice --voice-dir {} --dry-run    # 삭제 대상 미리보기\n"
        "  python main.py cleanup-voice --voice-dir {}              # 실제 정리\n"
        "  옵션: --keep-raw (raw_audio 보존) / --keep-asr (라벨 검수 결과 보존)",
        voice_dir, voice_dir,
    )
