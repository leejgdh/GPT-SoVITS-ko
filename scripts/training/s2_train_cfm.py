from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _bootstrap import setup_paths

setup_paths()

import torch
import utils
from loguru import logger
from module.data_utils import (
    TextAudioSpeakerCollateV3,
    TextAudioSpeakerCollateV4,
    TextAudioSpeakerLoaderV3,
    TextAudioSpeakerLoaderV4,
)
from module.lora import attach_lora
from module.models import SynthesizerTrnV3 as SynthesizerTrn
from module.speech_samples import load_speech_samples
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from tools.model_versions import FLOW_VERSIONS
from tools.training.best_weight import BestWeightKeeper
from tools.training.checkpoint import (
    load_pretrained,
    resume_or_load_pretrained,
    save_latest_checkpoint,
    save_weight_checkpoint,
)
from tools.training.config_builder import build_s2_cfm_config
from tools.training.data_helpers import SingleGPUBucketSampler
from tools.training.device import (
    configure_torch_backends,
    get_device,
    move_batch_to_device,
)
from tools.training.logging_utils import setup_training_logger, summarize
from tools.training.loop import TrainingState, backward_and_step, run_epochs
from tools.training.sample_split import fill_to_minimum, split_validation
from tools.training.sovits_validation import cfm_validation_loss

logging.getLogger("matplotlib").setLevel(logging.INFO)
logging.getLogger("h5py").setLevel(logging.INFO)
logging.getLogger("numba").setLevel(logging.INFO)

configure_torch_backends()


def train(hps) -> None:
    device = get_device()
    setup_training_logger(hps.data.exp_dir)
    logger.info(hps)
    writer = SummaryWriter(log_dir=hps.s2_ckpt_dir)

    torch.manual_seed(hps.train.seed)

    if hps.model.version == "v3":
        TextAudioSpeakerLoader = TextAudioSpeakerLoaderV3
        TextAudioSpeakerCollate = TextAudioSpeakerCollateV3
    else:
        TextAudioSpeakerLoader = TextAudioSpeakerLoaderV4
        TextAudioSpeakerCollate = TextAudioSpeakerCollateV4

    train_samples, val_samples = split_validation(
        load_speech_samples(hps.data.exp_dir, hps.data.sampling_rate, hps.data.hop_length, with_sv=False),
        hps.early_stopping.val_ratio, hps.train.seed,
    )
    train_dataset = TextAudioSpeakerLoader(hps.data, fill_to_minimum(train_samples))
    val_dataset = TextAudioSpeakerLoader(hps.data, val_samples)
    train_sampler = SingleGPUBucketSampler(
        train_dataset,
        hps.train.batch_size,
        [32, 300, 400, 500, 600, 700, 800, 900, 1000],
        shuffle=True,
    )
    collate_fn = TextAudioSpeakerCollate()
    train_loader = DataLoader(
        train_dataset,
        num_workers=5,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn,
        batch_sampler=train_sampler,
        persistent_workers=True,
        prefetch_factor=3,
    )

    net_g = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    lora_rank = hps.train.lora_rank if "lora_rank" in hps.train else None
    if lora_rank:
        load_pretrained(net_g, hps.train.pretrained_s2G)
        net_g.cfm = attach_lora(net_g.cfm, lora_rank)
    net_g = net_g.to(device)
    frozen = {name for name, parameter in net_g.named_parameters() if lora_rank and not parameter.requires_grad}

    optim_g = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, net_g.parameters()),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )

    state = TrainingState()
    start_epoch, global_step = resume_or_load_pretrained(
        hps.s2_ckpt_dir,
        net_g,
        optim_g,
        pretrained_path=None if lora_rank else hps.train.pretrained_s2G,
        train_loader_len=len(train_loader),
    )
    state.epoch = start_epoch
    state.global_step = global_step

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim_g, gamma=hps.train.lr_decay, last_epoch=-1,
    )
    for _ in range(start_epoch):
        scheduler_g.step()

    scaler = GradScaler(enabled=hps.train.fp16_run)

    def train_epoch(epoch: int) -> None:
        state.epoch = epoch
        _train_one_epoch(hps, net_g, optim_g, scaler, train_loader, state, device, writer)
        scheduler_g.step()

    def validate() -> float:
        loss = cfm_validation_loss(net_g, val_dataset, collate_fn, hps, device)
        writer.add_scalar("loss/val", loss, state.global_step)
        return loss

    def save_weight(epoch: int) -> str:
        return save_weight_checkpoint(
            {key: value for key, value in net_g.state_dict().items() if key not in frozen},
            f"{hps.name}_e{epoch}_s{state.global_step}", epoch, state.global_step, hps, lora_rank=lora_rank,
        )

    def save_resume_point(epoch: int) -> None:
        save_latest_checkpoint(net_g, optim_g, hps.train.learning_rate, epoch, hps.s2_ckpt_dir)

    run_epochs(
        start_epoch, hps.train,
        BestWeightKeeper(hps.s2_ckpt_dir, hps.early_stopping.patience, resumed=start_epoch > 1),
        train_epoch=train_epoch, validate=validate, save_weight=save_weight, save_resume_point=save_resume_point,
    )


def _train_one_epoch(
    hps,
    net_g: torch.nn.Module,
    optim_g: torch.optim.Optimizer,
    scaler: GradScaler,
    train_loader: DataLoader,
    state: TrainingState,
    device: torch.device,
    writer: SummaryWriter,
) -> None:
    epoch = state.epoch
    train_loader.batch_sampler.set_epoch(epoch)
    net_g.train()

    for batch_idx, batch in enumerate(tqdm(train_loader)):
        ssl, spec, mel, ssl_lengths, spec_lengths, text, text_lengths, mel_lengths = (
            move_batch_to_device(batch, device)
        )
        ssl.requires_grad = False

        with autocast(enabled=hps.train.fp16_run):
            cfm_loss = net_g(
                ssl, spec, mel, ssl_lengths, spec_lengths,
                text, text_lengths, mel_lengths,
                use_grad_ckpt=hps.train.grad_ckpt,
            )
            loss_gen_all = cfm_loss

        grad_norm_g = backward_and_step(loss_gen_all, optim_g, scaler, net_g.parameters())
        scaler.update()

        if state.global_step % hps.train.log_interval == 0:
            lr = optim_g.param_groups[0]["lr"]
            logger.info(
                "Train Epoch: {} [{:.0f}%]".format(epoch, 100.0 * batch_idx / len(train_loader))
            )
            logger.info([cfm_loss.item(), state.global_step, lr])
            summarize(
                writer=writer,
                global_step=state.global_step,
                scalars={
                    "loss/g/total": loss_gen_all,
                    "learning_rate": lr,
                    "grad_norm_g": grad_norm_g,
                },
            )

        state.global_step += 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SoVITS flow matching 모델 학습 — 싱글 GPU")
    parser.add_argument("--voice-dir", default=None, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")
    parser.add_argument(
        "--version", default="v3",
        choices=list(FLOW_VERSIONS),
        help="모델 버전 (기본: v3). step3/{version}/ 하위에 가중치를 저장한다.",
    )
    parser.add_argument(
        "-c", "--config-file", default=None,
        help="JSON 설정 파일 경로 (--voice-dir 미지정 시 사용)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="최대 에포크 수 (검증 loss 가 더 낮아지지 않으면 먼저 멈춤)")
    parser.add_argument("--batch-size", type=int, default=None, help="배치 크기")
    parser.add_argument("--save-every-epoch", type=int, default=None, help="이어서 학습할 지점의 저장 주기")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.voice_dir:
        config_path = build_s2_cfm_config(
            args.voice_dir,
            args.version,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_every_epoch=args.save_every_epoch,
        )
    elif args.config_file:
        config_path = args.config_file
    else:
        logger.error("--voice-dir 또는 -c/--config-file 중 하나를 지정하세요.")
        sys.exit(1)

    hps = utils.get_hparams_from_file(config_path)
    os.environ["CUDA_VISIBLE_DEVICES"] = hps.train.gpu_numbers.replace("-", ",")

    train(hps)
