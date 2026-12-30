from __future__ import annotations

import glob
import os
import shutil
import traceback
from collections import OrderedDict
from io import BytesIO
from time import time

import torch
from loguru import logger

from tools.model_versions import MODEL_VERSIONS


def _save_via_temp(data: object, path: str) -> None:
    dir_ = os.path.dirname(path)
    name = os.path.basename(path)
    tmp_path = "%s.pth" % time()
    torch.save(data, tmp_path)
    shutil.move(tmp_path, os.path.join(dir_, name))


def _save_with_version_header(data: object, path: str, version_byte: bytes) -> None:
    bio = BytesIO()
    torch.save(data, bio)
    bio.seek(0)
    raw = bio.getvalue()
    raw = version_byte + raw[2:]
    with open(path, "wb") as f:
        f.write(raw)


def save_training_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
    epoch: int,
    path: str,
) -> None:
    logger.info("Saving checkpoint at epoch {} to {}", epoch, path)
    state_dict = model.state_dict()
    _save_via_temp(
        {
            "model": state_dict,
            "iteration": epoch,
            "optimizer": optimizer.state_dict(),
            "learning_rate": learning_rate,
        },
        path,
    )


def save_latest_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
    epoch: int,
    ckpt_dir: str,
    prefix: str = "G",
) -> None:
    path = os.path.join(ckpt_dir, f"{prefix}_latest.pth")
    save_training_checkpoint(model, optimizer, learning_rate, epoch, path)


def save_weight_checkpoint(
    state_dict: dict,
    name: str,
    epoch: int,
    steps: int,
    hps,
    lora_rank: int | None = None,
) -> str:
    opt = OrderedDict()
    opt["weight"] = {key: value.half() for key, value in state_dict.items() if "enc_q" not in key}
    opt["config"] = hps
    opt["info"] = "%sepoch_%siteration" % (epoch, steps)
    if lora_rank:
        opt["lora_rank"] = lora_rank

    path = os.path.join(hps.save_weight_dir, f"{name}.pth")
    version = MODEL_VERSIONS[hps.model.version]
    header = version.lora_header if lora_rank else version.weight_header
    if header is not None:
        _save_with_version_header(opt, path, header)
    elif lora_rank or version.flow is not None:
        raise ValueError(f"{version.name} 은 이 방식의 가중치 저장을 지원하지 않습니다 (lora_rank={lora_rank})")
    else:
        _save_via_temp(opt, path)
    return path


def save_gpt_weight_checkpoint(
    state_dict: dict,
    config: dict,
    epoch: int,
    save_dir: str,
    exp_name: str,
) -> str:
    opt = OrderedDict()
    opt["weight"] = OrderedDict()
    for key in state_dict:
        opt["weight"][key] = state_dict[key].half()
    opt["config"] = config
    opt["info"] = "GPT-e%s" % epoch
    path = os.path.join(save_dir, f"{exp_name}-e{epoch}.ckpt")
    _save_via_temp(opt, path)
    return path


def load_training_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    skip_optimizer: bool = False,
) -> tuple[torch.nn.Module, torch.optim.Optimizer | None, float, int]:
    assert os.path.isfile(path), f"체크포인트를 찾을 수 없습니다: {path}"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    epoch = checkpoint["iteration"]
    learning_rate = checkpoint["learning_rate"]

    if optimizer is not None and not skip_optimizer and checkpoint["optimizer"] is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    saved_state = checkpoint["model"]
    current_state = model.state_dict()
    new_state = {}
    for k, v in current_state.items():
        try:
            new_state[k] = saved_state[k]
            assert saved_state[k].shape == v.shape, (saved_state[k].shape, v.shape)
        except Exception:
            traceback.print_exc()
            logger.error("error, {} is not in the checkpoint", k)
            new_state[k] = v

    model.load_state_dict(new_state)
    logger.info("Loaded checkpoint '{}' (epoch {})", path, epoch)
    return model, optimizer, learning_rate, epoch


def latest_checkpoint_path(dir_path: str, regex: str = "G_*.pth") -> str:
    f_list = glob.glob(os.path.join(dir_path, regex))
    f_list.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    return f_list[-1]


def load_pretrained(model: torch.nn.Module, path: str) -> None:
    state = torch.load(path, map_location="cpu", weights_only=False)["weight"]
    model_state = model.state_dict()
    filtered = {
        k: v for k, v in state.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    skipped = set(state.keys()) - set(filtered.keys())
    result = model.load_state_dict(filtered, strict=False)
    if skipped:
        logger.warning("shape mismatch로 스킵된 키: {}", skipped)
    logger.info("loaded pretrained {}: {}", path, result)


def resume_or_load_pretrained(
    ckpt_dir: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    pretrained_path: str | None = None,
    train_loader_len: int = 1,
    ckpt_pattern: str = "G_*.pth",
    discriminator: torch.nn.Module | None = None,
    optim_d: torch.optim.Optimizer | None = None,
    pretrained_d_path: str | None = None,
) -> tuple[int, int]:
    try:
        _, _, _, epoch = load_training_checkpoint(
            latest_checkpoint_path(ckpt_dir, ckpt_pattern),
            model, optimizer,
        )
        if discriminator is not None and optim_d is not None:
            load_training_checkpoint(
                latest_checkpoint_path(ckpt_dir, "D_*.pth"),
                discriminator, optim_d,
            )
        start_epoch = epoch + 1
        global_step = (start_epoch - 1) * train_loader_len
        logger.info("Resumed from epoch {}", epoch)
    except Exception:
        start_epoch = 1
        global_step = 0
        if pretrained_path and os.path.exists(pretrained_path):
            load_pretrained(model, pretrained_path)
        if discriminator is not None and pretrained_d_path and os.path.exists(pretrained_d_path):
            load_pretrained(discriminator, pretrained_d_path)

    return start_epoch, global_step
