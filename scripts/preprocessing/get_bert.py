from __future__ import annotations

import argparse
import ast
import os
import shutil
import sys

import torch
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _bootstrap import setup_paths

setup_paths()

from feature_extractor.korean_bert import BERT_REPOS, KoreanBert

from tools.training.data_helpers import merge_partitioned_files


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="한국어 BERT 특징 추출")
    parser.add_argument("--voice-dir", required=True)
    parser.add_argument("--bert", required=True, choices=list(BERT_REPOS))
    parser.add_argument("--version", default="v2Pro")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    preprocessed = os.path.join(args.voice_dir, "step2", args.version)
    output_dir = os.path.join(preprocessed, "05_bert")
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir)
    merge_partitioned_files(preprocessed)

    cuda = torch.cuda.is_available()
    bert = KoreanBert(args.bert, "cuda" if cuda else "cpu", is_half=cuda)

    saved = 0
    with open(os.path.join(preprocessed, "name2text.txt"), encoding="utf8") as f:
        for line in f.read().strip("\n").split("\n"):
            name, phones, word2ph, text = line.split("\t")
            alignment = ast.literal_eval(word2ph)
            if alignment is None:
                logger.warning("word2ph 없음, 건너뜀: {}", name)
                continue
            feature = bert.extract(text, alignment)
            phone_count = len(phones.split(" "))
            if feature.shape[1] != phone_count:
                raise ValueError(f"BERT 특징과 음소 길이가 다름: {name} {feature.shape[1]} != {phone_count}")
            torch.save(feature.cpu(), os.path.join(output_dir, f"{name}.pt"))
            saved += 1
    logger.info("BERT 특징 저장: {}개 -> {}", saved, output_dir)


if __name__ == "__main__":
    main()
