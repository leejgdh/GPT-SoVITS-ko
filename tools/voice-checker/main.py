from __future__ import annotations

import argparse
import logging as _logging
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger


_CONSOLE_FMT = (
    "{time:YYYY-MM-DD HH:mm:ss,SSS} [{extra[request_id]}] "
    "[<level>{level}</level>] {name}: {message}"
)
_FILE_FMT = (
    "{time:YYYY-MM-DD HH:mm:ss,SSS} [{extra[request_id]}] "
    "[{level}] {name}: {message}"
)

_PROJECT_ROOT = Path(__file__).resolve().parent
_GPT_SOVITS_ROOT = _PROJECT_ROOT.parent.parent

if str(_GPT_SOVITS_ROOT) not in sys.path:
    sys.path.insert(0, str(_GPT_SOVITS_ROOT))
load_dotenv(_GPT_SOVITS_ROOT / ".env", override=True)

from src.config.config import VoiceCheckerConfig, load_config
from src.exceptions import ConfigError
from src.voices.quality_labels import (
    BAD,
    GOOD,
    UNLABELED,
    count_labels,
    list_audio,
    quality_labels_path,
    read_quality_labels,
    vocal_dir_of,
    write_quality_labels,
)

_LOG_DIR = _GPT_SOVITS_ROOT / "logs"


def _setup_logger(
    root_name: str,
    level: str = "INFO",
    log_dir: Path | None = None,
) -> None:
    logger.remove()

    def _patcher(record: dict) -> None:
        name = record["name"] or ""
        if name.startswith("src."):
            name = name[4:]
        if name == "__main__":
            record["name"] = root_name
        elif not name.startswith(f"{root_name}."):
            record["name"] = f"{root_name}.{name}"

    logger.configure(extra={"request_id": "-"}, patcher=_patcher)
    logger.add(
        sys.stderr, format=_CONSOLE_FMT,
        level=level.upper(), colorize=True,
    )

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_dir / f"{root_name}.log"),
            format=_FILE_FMT, level="DEBUG",
            rotation="10 MB", retention=5, encoding="utf-8",
        )

    class _InterceptHandler(_logging.Handler):
        def emit(self, record: _logging.LogRecord) -> None:
            try:
                lvl: str | int = logger.level(record.levelname).name
            except ValueError:
                lvl = record.levelno
            frame, depth = _logging.currentframe(), 2
            while frame and frame.f_code.co_filename == _logging.__file__:
                frame = frame.f_back
                depth += 1
            logger.opt(depth=depth, exception=record.exc_info).log(
                lvl, record.getMessage(),
            )

    _logging.basicConfig(
        handlers=[_InterceptHandler()], level=0, force=True,
    )


def _find_audio(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return list_audio(path)
    logger.error("입력 경로가 유효하지 않습니다: {}", path)
    sys.exit(1)


def _cmd_import(args: argparse.Namespace) -> None:
    _setup_logger("voice_checker", level="INFO")

    voice_dir = Path(args.voice_dir)
    if not voice_dir.is_dir():
        logger.error("voice 폴더가 없습니다: {}", voice_dir)
        sys.exit(1)
    audio_files = _find_audio(Path(args.input))
    if not audio_files:
        logger.warning("오디오 파일이 없습니다: {}", args.input)
        return

    vocal_dir = vocal_dir_of(voice_dir)
    vocal_dir.mkdir(parents=True, exist_ok=True)
    labels_path = quality_labels_path(voice_dir)
    labels = read_quality_labels(labels_path)

    copied = 0
    for src in audio_files:
        dst = vocal_dir / src.name
        if dst.exists():
            continue
        shutil.copy2(src, dst)
        labels[src.name] = UNLABELED
        copied += 1
    write_quality_labels(labels_path, labels)

    counts = count_labels([labels.get(path.name, UNLABELED) for path in list_audio(vocal_dir)])
    logger.info(
        "import 완료: 복사 {} / 스킵 {} / 전체 {} (good {} / bad {} / unlabeled {})",
        copied, len(audio_files) - copied, sum(counts.values()), counts[GOOD], counts[BAD], counts[UNLABELED],
    )


def _cmd_serve(args: argparse.Namespace) -> None:
    _setup_logger("voice_checker", level="INFO")
    logger.warning(
        "serve 커맨드는 메인 서버에 통합되었습니다.\n"
        "  → 프로젝트 루트에서 'python main.py serve' 실행 후\n"
        "  → http://localhost:8000/voice-checker/labeling 접속",
    )


def _load_vc_config(path: str) -> VoiceCheckerConfig:
    try:
        config = load_config(Path(path)).voice_checker
    except ConfigError as exc:
        logger.error("설정 로드 실패: {}", exc)
        sys.exit(1)
    if config is None:
        logger.error("설정에 voice_checker 섹션이 없습니다: {}", path)
        sys.exit(1)
    return config


def _cmd_train(args: argparse.Namespace) -> None:
    from vc.trainer import run_training

    config = _load_vc_config(args.config)

    _setup_logger(
        "voice_checker",
        level="DEBUG" if args.verbose else "INFO",
        log_dir=_LOG_DIR,
    )

    data_dir = vocal_dir_of(args.voice_dir)
    labels_file = quality_labels_path(args.voice_dir)
    for path in (data_dir, labels_file):
        if not path.exists():
            logger.error("학습에 필요한 자료가 없습니다: {}", path)
            sys.exit(1)

    run_training(config, data_dir, labels_file, Path(config.inference.model_path))


def _cmd_predict(args: argparse.Namespace) -> None:
    from vc.predictor import VoiceQualityPredictor

    config = _load_vc_config(args.config)

    _setup_logger(
        "voice_checker",
        level="DEBUG" if args.verbose else "INFO",
    )

    model_path = args.model or config.inference.model_path
    if not os.path.exists(model_path):
        logger.error("모델 파일을 찾을 수 없습니다: {}", model_path)
        sys.exit(1)

    predictor = VoiceQualityPredictor(model_path, config)
    threshold = config.inference.threshold if args.threshold is None else args.threshold

    targets = _find_audio(Path(args.input))

    good_count = 0
    bad_count = 0
    for path in targets:
        is_good, confidence = predictor.predict(str(path), threshold)
        label = "good" if is_good else "bad"
        if is_good:
            good_count += 1
        else:
            bad_count += 1
        logger.info("{}: {} (confidence={:.3f})", path.name, label, confidence)

    if len(targets) > 1:
        logger.info("결과: good {} / bad {} / 전체 {}", good_count, bad_count, len(targets))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Voice Checker — 오디오 품질 이진 분류 도구",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    sp_import = sub.add_parser("import", help="오디오 파일을 voice 의 step1/03_vocal 에 수집")
    sp_import.add_argument("input", help="오디오 파일 또는 폴더 경로")
    sp_import.add_argument("--voice-dir", required=True, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")

    sp_serve = sub.add_parser("serve", help="라벨링 UI 서버 실행")
    sp_serve.add_argument("-v", "--verbose", action="store_true")
    sp_serve.add_argument("-c", "--config", default="config.yaml")
    sp_serve.add_argument("--host", default=None)
    sp_serve.add_argument("--port", type=int, default=None)

    sp_train = sub.add_parser("train", help="CNN 모델 학습")
    sp_train.add_argument("-v", "--verbose", action="store_true")
    sp_train.add_argument("-c", "--config", default="config.yaml")
    sp_train.add_argument("--voice-dir", required=True, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")

    sp_predict = sub.add_parser("predict", help="오디오 품질 예측")
    sp_predict.add_argument("input", help="오디오 파일 또는 폴더 경로")
    sp_predict.add_argument("-v", "--verbose", action="store_true")
    sp_predict.add_argument("-c", "--config", default="config.yaml")
    sp_predict.add_argument("-m", "--model", default=None, help="모델 파일 경로")
    sp_predict.add_argument("-t", "--threshold", type=float, default=None, help="분류 임계값")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    commands = {
        "import": _cmd_import,
        "serve": _cmd_serve,
        "train": _cmd_train,
        "predict": _cmd_predict,
    }

    handler = commands.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
