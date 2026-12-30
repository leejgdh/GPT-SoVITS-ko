from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _bootstrap import setup_paths

setup_paths()

import soundfile as sf
from loguru import logger
from tqdm import tqdm

from src.dataset.files import list_audio_files
from tools.audio.voice_isolator import VoiceIsolator
from tools.utils.audio import load_audio

_POLICIES = ["foreground", "both"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Voice Isolator 목소리 분리")
    parser.add_argument("--voice-dir", required=True, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")
    parser.add_argument("-i", "--input-folder", default=None, help="입력 오디오 폴더 (기본: {voice-dir}/raw_audio)")
    parser.add_argument("-o", "--output-folder", default=None, help="출력 폴더 (기본: {voice-dir}/step1/01_isolated)")
    parser.add_argument(
        "--policy", default="foreground", choices=_POLICIES,
        help="남길 목소리 (foreground=주 화자, both=함께 말하는 사람까지, 기본: foreground)",
    )
    args = parser.parse_args()
    if args.input_folder is None:
        args.input_folder = os.path.join(args.voice_dir, "raw_audio")
    if args.output_folder is None:
        args.output_folder = os.path.join(args.voice_dir, "step1", "01_isolated")
    return args


def main() -> None:
    args = _parse_args()

    names = list_audio_files(args.input_folder)
    if not names:
        logger.error("입력 음성이 없습니다: {}", args.input_folder)
        sys.exit(1)

    isolator = VoiceIsolator(args.policy)
    os.makedirs(args.output_folder, exist_ok=True)

    failed = 0
    for name in tqdm(names):
        try:
            voice = isolator.isolate(load_audio(os.path.join(args.input_folder, name), isolator.sample_rate))
            out_path = os.path.join(args.output_folder, f"{os.path.splitext(name)[0]}.wav")
            sf.write(out_path, voice, isolator.sample_rate, subtype="PCM_24")
        except Exception:
            failed += 1
            logger.exception("목소리 분리 실패: {}", name)

    logger.info("목소리 분리 완료: {} 개 중 {} 개 실패", len(names), failed)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
