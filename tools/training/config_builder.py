from __future__ import annotations

import json
import os

import yaml
from loguru import logger

from tools.model_versions import FLOW_VERSIONS, MODEL_VERSIONS
from tools.training.data_helpers import merge_partitioned_files
from tools.utils.download import ensure_pretrained

_DEFAULT_S1_TEMPLATE = "GPT_SoVITS/configs/s1longer-v2.yaml"
_CFM_MAX_EPOCHS = 16


def _derive_paths(voice_dir: str, version: str) -> tuple[str, str, str]:
    preprocessed = os.path.join(voice_dir, "step2", version)
    trained = os.path.join(voice_dir, "step3", version)
    exp_name = os.path.basename(os.path.normpath(voice_dir))
    return preprocessed, trained, exp_name


def build_s1_config(
    voice_dir: str,
    version: str = "v2Pro",
    template: str = _DEFAULT_S1_TEMPLATE,
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    save_every_n_epoch: int | None = None,
    bert: str | None = None,
) -> str:
    preprocessed, trained, exp_name = _derive_paths(voice_dir, version)
    merge_partitioned_files(preprocessed)

    with open(template, "r") as f:
        config = yaml.full_load(f)

    config["train_semantic_path"] = os.path.join(preprocessed, "name2semantic.tsv")
    config["train_phoneme_path"] = os.path.join(preprocessed, "name2text.txt")
    config["output_dir"] = os.path.join(trained, "01_gpt_logs")

    if bert is not None:
        config["data"]["bert_dir"] = os.path.join(preprocessed, "05_bert")
        config["model"]["bert"] = bert

    config["pretrained_s1"] = ensure_pretrained(MODEL_VERSIONS[version].gpt)

    config["train"]["half_weights_save_dir"] = os.path.join(trained, "02_gpt_weights")
    config["train"]["exp_name"] = exp_name
    config["train"].setdefault("if_dpo", False)

    if epochs is not None:
        config["train"]["epochs"] = epochs
    if batch_size is not None:
        config["train"]["batch_size"] = batch_size
    if save_every_n_epoch is not None:
        config["train"]["save_every_n_epoch"] = save_every_n_epoch

    config_path = os.path.join(trained, "s1_config.yaml")
    os.makedirs(trained, exist_ok=True)
    os.makedirs(config["train"]["half_weights_save_dir"], exist_ok=True)
    os.makedirs(config["output_dir"], exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info("s1 설정 생성: {}", config_path)
    return config_path


def _build_s2_config(voice_dir: str, version: str, train_overrides: dict) -> str:
    preprocessed, trained, exp_name = _derive_paths(voice_dir, version)
    merge_partitioned_files(preprocessed)

    model_version = MODEL_VERSIONS[version]
    with open(model_version.train_config, "r") as f:
        config = json.load(f)

    config["data"]["exp_dir"] = preprocessed
    config["s2_ckpt_dir"] = os.path.join(trained, "03_sovits_logs")
    config["save_weight_dir"] = os.path.join(trained, "04_sovits_weights")
    config["name"] = exp_name
    config["version"] = version
    config["model"]["version"] = version
    config["train"]["pretrained_s2G"] = ensure_pretrained(model_version.sovits)
    config["train"]["gpu_numbers"] = "0"
    config["train"] |= {key: value for key, value in train_overrides.items() if value is not None}

    config_path = os.path.join(trained, "s2_config.json")
    os.makedirs(config["s2_ckpt_dir"], exist_ok=True)
    os.makedirs(config["save_weight_dir"], exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info("s2 설정 생성: {}", config_path)
    return config_path


def build_s2_vits_config(
    voice_dir: str,
    version: str = "v2Pro",
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    save_every_epoch: int | None = None,
) -> str:
    return _build_s2_config(voice_dir, version, {
        "pretrained_s2D": ensure_pretrained(MODEL_VERSIONS[version].sovits.replace("s2G", "s2D")),
        "epochs": epochs,
        "batch_size": batch_size,
        "save_every_epoch": save_every_epoch,
    })


def build_s2_cfm_config(
    voice_dir: str,
    version: str = "v3",
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    save_every_epoch: int | None = None,
) -> str:
    return _build_s2_config(voice_dir, version, {
        "grad_ckpt": True,
        "lora_rank": FLOW_VERSIONS[version].lora_rank,
        "epochs": _CFM_MAX_EPOCHS if epochs is None else epochs,
        "batch_size": 1 if batch_size is None else batch_size,
        "save_every_epoch": save_every_epoch,
    })
