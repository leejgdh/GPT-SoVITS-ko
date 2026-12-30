from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from loguru import logger
from torch.cuda.amp import GradScaler

from tools.training.best_weight import BestWeightKeeper


@dataclass
class TrainingState:
    global_step: int = 0
    epoch: int = 1


def backward_and_step(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    parameters,
) -> float:
    from module.commons import clip_grad_value_

    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = clip_grad_value_(parameters, None)
    scaler.step(optimizer)
    return grad_norm


def run_epochs(
    start_epoch: int,
    train_config,
    keeper: BestWeightKeeper,
    *,
    train_epoch: Callable[[int], None],
    validate: Callable[[], float],
    save_weight: Callable[[int], str],
    save_resume_point: Callable[[int], None],
) -> None:
    logger.info("epoch {} 부터 학습 시작, 최대 {}", start_epoch, train_config.epochs)
    for epoch in range(start_epoch, train_config.epochs + 1):
        if keeper.should_stop(epoch - 1):
            break
        train_epoch(epoch)
        keeper.update(epoch, validate(), partial(save_weight, epoch))
        is_last = epoch == train_config.epochs or keeper.should_stop(epoch)
        if is_last or epoch % train_config.save_every_epoch == 0:
            save_resume_point(epoch)
    logger.info("SoVITS 학습 종료, 사용할 가중치 {}", keeper.best)
