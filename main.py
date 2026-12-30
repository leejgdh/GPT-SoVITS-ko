from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env", override=True)

from src.cli.parser import build_parser

_INFER_COMMANDS = {"serve", "cleanup-voice"}

_TRAIN_COMMANDS = {
    "pipeline",
    "step1", "step2", "step3", "step4",
    "isolate", "slice", "asr", "classify",
    "get-text", "get-bert", "get-hubert", "get-sv", "get-semantic",
    "train-gpt", "train-sovits",
}


def _is_infer_only() -> bool:
    return os.environ.get("TTS_MODE", "").lower() == "infer"


def _load_handler(command: str):
    if command in _INFER_COMMANDS:
        if command == "serve":
            from src.cli.serve import cmd_serve
            return cmd_serve
        if command == "cleanup-voice":
            from src.cli.pipeline import cmd_cleanup_voice
            return cmd_cleanup_voice

    if command in _TRAIN_COMMANDS:
        if _is_infer_only():
            sys.stderr.write(
                f"명령 '{command}' 은 학습 이미지에서만 사용 가능합니다.\n"
                "현재 이미지는 추론 전용 (TTS_MODE=infer) — training extras 가 없습니다.\n"
                "학습 이미지 빌드: docker build --target train -t tts:train .\n"
            )
            sys.exit(2)
        from src.cli import pipeline as p
        return {
            "pipeline": p.cmd_pipeline,
            "step1": p.cmd_step1,
            "step2": p.cmd_step2,
            "step3": p.cmd_step3,
            "step4": p.cmd_step4,
            "isolate": p.cmd_isolate,
            "slice": p.cmd_slice,
            "asr": p.cmd_asr,
            "classify": p.cmd_classify,
            "get-text": p.cmd_get_text,
            "get-bert": p.cmd_get_bert,
            "get-hubert": p.cmd_get_hubert,
            "get-sv": p.cmd_get_sv,
            "get-semantic": p.cmd_get_semantic,
            "train-gpt": p.cmd_train_gpt,
            "train-sovits": p.cmd_train_sovits,
        }[command]

    return None


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        args.command = "serve"
        for attr, default in [
            ("verbose", False), ("config", "config.yaml"),
            ("host", None), ("port", None),
        ]:
            if not hasattr(args, attr):
                setattr(args, attr, default)

    handler = _load_handler(args.command)
    if handler is None:
        sys.stderr.write(f"알 수 없는 명령: {args.command}\n")
        sys.exit(2)

    if args.command in _TRAIN_COMMANDS:
        if args.no_server:
            handler(args)
        else:
            from src.cli.server import start_server_background, wait_for_server
            config_path = getattr(args, "config", "config.yaml")
            start_server_background(config_path)
            handler(args)
            wait_for_server()
    else:
        handler(args)


if __name__ == "__main__":
    main()
