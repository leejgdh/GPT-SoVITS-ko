from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass

from loguru import logger

from src.atomic_file import atomic_write

_STATE_FILENAME = "best_weight.json"


@dataclass(frozen=True)
class BestWeight:
    epoch: int
    loss: float
    path: str


class BestWeightKeeper:
    def __init__(self, state_dir: str, patience: int, *, resumed: bool) -> None:
        self._state_path = os.path.join(state_dir, _STATE_FILENAME)
        self._patience = patience
        self._best = self._restore() if resumed else None

    @property
    def best(self) -> BestWeight | None:
        return self._best

    def update(self, epoch: int, loss: float, save: Callable[[], str]) -> None:
        if self._best is None or loss < self._best.loss:
            self._replace(BestWeight(epoch, loss, save()))
        logger.info(
            "epoch {}: 검증 loss {:.4f}, 가장 낮은 epoch {} ({:.4f})", epoch, loss, self._best.epoch, self._best.loss,
        )

    def should_stop(self, epoch: int) -> bool:
        return self._best is not None and epoch - self._best.epoch >= self._patience

    def _restore(self) -> BestWeight | None:
        if not os.path.exists(self._state_path):
            return None
        with open(self._state_path, encoding="utf-8") as f:
            best = BestWeight(**json.load(f))
        if not os.path.exists(best.path):
            logger.info("기록된 가중치가 없어 가장 낮은 검증 loss 를 다시 찾습니다: {}", best.path)
            return None
        return best

    def _replace(self, best: BestWeight) -> None:
        previous = self._best
        self._best = best
        with atomic_write(self._state_path) as f:
            json.dump(asdict(best), f, ensure_ascii=False, indent=2)
        if previous is not None and previous.path != best.path and os.path.exists(previous.path):
            os.remove(previous.path)
