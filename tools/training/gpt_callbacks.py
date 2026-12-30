from __future__ import annotations

from functools import partial

from loguru import logger
from pytorch_lightning import Callback, LightningModule, Trainer

from tools.training.best_weight import BestWeightKeeper
from tools.training.checkpoint import save_gpt_weight_checkpoint

VAL_LOSS = "val_loss"


class BestWeightSaver(Callback):
    def __init__(self, keeper: BestWeightKeeper, config: dict, save_dir: str, exp_name: str) -> None:
        self._keeper = keeper
        self._config = config
        self._save_dir = save_dir
        self._exp_name = exp_name

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        epoch = trainer.current_epoch + 1
        self._keeper.update(
            epoch, trainer.callback_metrics[VAL_LOSS].item(), partial(self._save, pl_module, epoch),
        )
        if self._keeper.should_stop(epoch):
            trainer.should_stop = True

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        logger.info("GPT 학습 종료: {} epoch 까지 학습, 사용할 가중치 {}", trainer.current_epoch, self._keeper.best)

    def _save(self, pl_module: LightningModule, epoch: int) -> str:
        return save_gpt_weight_checkpoint(
            pl_module.state_dict(), self._config, epoch, self._save_dir, self._exp_name,
        )
