from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _bootstrap import setup_paths

setup_paths()

if "_CUDA_VISIBLE_DEVICES" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["_CUDA_VISIBLE_DEVICES"]

import torch
from AR.data.data_module import Text2SemanticDataModule
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from AR.utils import get_newest_ckpt
from AR.utils.io import load_yaml_config
from feature_extractor.korean_bert import BERT_REPOS
from loguru import logger as log
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from tools.model_versions import MODEL_VERSIONS
from tools.training.best_weight import BestWeightKeeper
from tools.training.config_builder import build_s1_config
from tools.training.gpt_callbacks import BestWeightSaver

logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
torch.set_float32_matmul_precision("high")


def train(config_path: str) -> None:
    config = load_yaml_config(config_path)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = output_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(config["train"]["seed"], workers=True)
    try:
        newest_ckpt_name = get_newest_ckpt(os.listdir(ckpt_dir))
        ckpt_path = ckpt_dir / newest_ckpt_name
    except Exception:
        ckpt_path = None
    log.info("ckpt_path: {}", ckpt_path)
    callbacks = [
        BestWeightSaver(
            BestWeightKeeper(
                str(output_dir), config["early_stopping"]["patience"], resumed=ckpt_path is not None,
            ),
            config, config["train"]["half_weights_save_dir"], config["train"]["exp_name"],
        ),
        ModelCheckpoint(
            dirpath=ckpt_dir,
            save_top_k=1,
            every_n_epochs=config["train"]["save_every_n_epoch"],
            save_on_train_epoch_end=True,
        ),
    ]
    logger = TensorBoardLogger(name=output_dir.stem, save_dir=output_dir)
    os.environ["USE_LIBUV"] = "0"
    trainer: Trainer = Trainer(
        max_epochs=config["train"]["epochs"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        inference_mode=False,
        devices=1,
        benchmark=False,
        fast_dev_run=False,
        strategy="auto",
        precision=config["train"]["precision"],
        logger=logger,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        use_distributed_sampler=False,
    )

    model = Text2SemanticLightningModule(config)
    data_module = Text2SemanticDataModule(
        config,
        semantic_path=config["train_semantic_path"],
        phoneme_path=config["train_phoneme_path"],
    )

    trainer.fit(model, data_module, ckpt_path=ckpt_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPT (AR) 모델 학습")
    parser.add_argument("--voice-dir", default=None, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")
    parser.add_argument(
        "--version", default="v2Pro",
        choices=list(MODEL_VERSIONS),
        help="모델 버전 (기본: v2Pro). step3/{version}/ 하위에 가중치를 저장한다.",
    )
    parser.add_argument(
        "-c", "--config-file", default=None,
        help="YAML 설정 파일 경로 (--voice-dir 미지정 시 사용)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="최대 에포크 수 (검증 loss 가 더 낮아지지 않으면 먼저 멈춤)")
    parser.add_argument("--batch-size", type=int, default=None, help="배치 크기")
    parser.add_argument("--save-every-n-epoch", type=int, default=None, help="체크포인트 저장 주기")
    parser.add_argument("--bert", default=None, choices=list(BERT_REPOS), help="한국어 BERT 이름")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.voice_dir:
        config_path = build_s1_config(
            args.voice_dir,
            version=args.version,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_every_n_epoch=args.save_every_n_epoch,
            bert=args.bert,
        )
    elif args.config_file:
        config_path = args.config_file
    else:
        log.error("--voice-dir 또는 -c/--config-file 중 하나를 지정하세요.")
        sys.exit(1)

    train(config_path)
