from __future__ import annotations

import os

from loguru import logger
from pytorch_lightning import Callback, LightningModule, Trainer

from tools.training.checkpoint import save_gpt_weight_checkpoint

VAL_LOSS = "val_loss"


class BestWeightSaver(Callback):
    def __init__(self, config: dict, save_dir: str, exp_name: str) -> None:
        self._config = config
        self._save_dir = save_dir
        self._exp_name = exp_name
        self._best_loss = float("inf")
        self._best_epoch: int | None = None
        self._best_path: str | None = None

    def state_dict(self) -> dict:
        return {"best_loss": self._best_loss, "best_epoch": self._best_epoch, "best_path": self._best_path}

    def load_state_dict(self, state_dict: dict) -> None:
        best_path = state_dict["best_path"]
        if best_path is None or not os.path.exists(best_path):
            logger.info("재개 지점에 기록된 가중치가 없어 가장 낮은 검증 loss 를 다시 찾습니다: {}", best_path)
            return
        self._best_loss = state_dict["best_loss"]
        self._best_epoch = state_dict["best_epoch"]
        self._best_path = best_path

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        epoch = trainer.current_epoch + 1
        loss = trainer.callback_metrics[VAL_LOSS].item()
        improved = loss < self._best_loss
        if improved:
            self._replace_best(pl_module, epoch, loss)
        logger.info(
            "epoch {}: 검증 loss {:.4f}, 가장 낮은 epoch {} ({:.4f})", epoch, loss, self._best_epoch, self._best_loss,
        )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        logger.info(
            "GPT 학습 종료: {} epoch 까지 학습, epoch {} 가중치 사용 (검증 loss {:.4f}): {}",
            trainer.current_epoch, self._best_epoch, self._best_loss, self._best_path,
        )

    def _replace_best(self, pl_module: LightningModule, epoch: int, loss: float) -> None:
        previous = self._best_path
        self._best_path = save_gpt_weight_checkpoint(
            pl_module.state_dict(), self._config, epoch, self._save_dir, self._exp_name,
        )
        self._best_epoch = epoch
        self._best_loss = loss
        if previous is not None and previous != self._best_path and os.path.exists(previous):
            os.remove(previous)
