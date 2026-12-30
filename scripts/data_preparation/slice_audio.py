from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _bootstrap import setup_paths

setup_paths()

import numpy as np
from loguru import logger
from scipy.io import wavfile

from src.atomic_file import atomic_write
from src.dataset.files import list_audio_files
from src.exceptions import LeftoverSlicesError
from tools.audio.slicer import Slicer
from tools.utils.audio import load_audio

_SAMPLE_RATE = 32000
_SPEECH_RANGE_DB = 40
_SPEECH_PERCENTILE = 95


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="무음 기반 오디오 슬라이싱")
    parser.add_argument("--voice-dir", required=True, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")
    parser.add_argument("--inp", default=None, help="입력 오디오 파일 또는 폴더 (기본: {voice-dir}/step1/01_isolated)")
    parser.add_argument("--output-dir", default=None, help="출력 폴더 (기본: {voice-dir}/step1/03_vocal)")
    parser.add_argument("--threshold", type=float, default=-9, help="말소리 크기 대비 무음 판정 임계값 dB (기본: -9)")
    parser.add_argument("--min-length", type=int, default=4000, help="최소 세그먼트 길이 ms (기본: 4000)")
    parser.add_argument("--min-interval", type=int, default=300, help="최소 무음 간격 ms (기본: 300)")
    parser.add_argument("--hop-size", type=int, default=10, help="볼륨 곡선 hop size ms (기본: 10)")
    parser.add_argument("--max-sil-kept", type=int, default=500, help="세그먼트 앞뒤 최대 무음 유지 ms (기본: 500)")
    parser.add_argument("--max", type=float, default=0.9, help="정규화 최대값 (기본: 0.9)")
    parser.add_argument("--alpha", type=float, default=0.25, help="정규화 믹싱 비율 (기본: 0.25)")
    parser.add_argument("--i-part", type=int, default=0, help="파티션 인덱스 (분산 처리용)")
    parser.add_argument("--all-parts", type=int, default=1, help="총 파티션 수")
    args = parser.parse_args()
    if args.inp is None:
        args.inp = os.path.join(args.voice_dir, "step1", "01_isolated")
    if args.output_dir is None:
        args.output_dir = os.path.join(args.voice_dir, "step1", "03_vocal")
    return args


def _input_files(inp: str) -> list[str]:
    if os.path.isfile(inp):
        return [inp]
    return [os.path.join(inp, name) for name in list_audio_files(inp)]


def _leftovers(output_dir: str, source: str, written: set[str]) -> list[str]:
    derived = re.compile(rf"(vocal_)?{re.escape(source)}_\d{{10}}_\d{{10}}\.")
    return [name for name in list_audio_files(output_dir) if derived.match(name) and name not in written]


def _normalize(chunk: np.ndarray, peak: float, loudest: float, alpha: float) -> np.ndarray:
    if peak > 1:
        chunk = chunk / peak
    return chunk / peak * (loudest * alpha) + (1 - alpha) * chunk


def _speech_level(audio: np.ndarray, hop_ms: int) -> float:
    hop = _SAMPLE_RATE * hop_ms // 1000
    frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
    levels = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), np.finfo(np.float32).tiny))
    return float(np.percentile(levels[levels > levels.max() - _SPEECH_RANGE_DB], _SPEECH_PERCENTILE))


def _slice_file(inp_path: str, args: argparse.Namespace) -> None:
    source = os.path.basename(inp_path)
    audio = load_audio(inp_path, _SAMPLE_RATE)
    threshold = _speech_level(audio, args.hop_size) + args.threshold
    slicer = Slicer(
        sr=_SAMPLE_RATE,
        threshold=threshold,
        min_length=args.min_length,
        min_interval=args.min_interval,
        hop_size=args.hop_size,
        max_sil_kept=args.max_sil_kept,
    )
    chunks: dict[str, np.ndarray] = {}
    for chunk, start, end in slicer.slice(audio):
        peak = float(np.abs(chunk).max())
        if peak > 0:
            chunks[f"{source}_{start:010d}_{end:010d}.wav"] = _normalize(chunk, peak, args.max, args.alpha)

    leftovers = _leftovers(args.output_dir, source, set(chunks))
    if leftovers:
        raise LeftoverSlicesError(
            f"'{source}' 에서 예전에 자른 음성 {len(leftovers)} 개가 {args.output_dir} 에 남아 있습니다. "
            "지운 뒤 다시 실행하거나 새 voice 에서 실행하세요.",
        )

    for name, chunk in chunks.items():
        with atomic_write(os.path.join(args.output_dir, name), binary=True) as f:
            wavfile.write(f, _SAMPLE_RATE, (chunk * 32767).astype(np.int16))
    logger.info("{} -> {} 개 (무음 기준 {:.1f} dB)", source, len(chunks), threshold)


def main() -> None:
    args = _parse_args()

    input_files = _input_files(args.inp)
    if not input_files:
        logger.error("입력 음성이 없습니다: {}", args.inp)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    failed = 0
    for inp_path in input_files[args.i_part :: args.all_parts]:
        try:
            _slice_file(inp_path, args)
        except LeftoverSlicesError as e:
            failed += 1
            logger.error("{}", e)
        except Exception:
            failed += 1
            logger.exception("슬라이싱 실패: {}", os.path.basename(inp_path))

    logger.info("슬라이싱 완료: {} 개 실패", failed)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
