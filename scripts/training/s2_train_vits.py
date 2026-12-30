from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _bootstrap import setup_paths

setup_paths()

import torch
import utils
from loguru import logger
from module import commons
from module.data_utils import (
    TextAudioSpeakerCollate,
    TextAudioSpeakerLoader,
)
from module.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from module.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from module.models import (
    MultiPeriodDiscriminator,
    SynthesizerTrn,
)
from module.speech_samples import load_speech_samples
from torch.cuda.amp import GradScaler, autocast
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from tools.model_versions import SPEAKER_EMBEDDING_VERSIONS
from tools.training.best_weight import BestWeightKeeper
from tools.training.checkpoint import (
    resume_or_load_pretrained,
    save_latest_checkpoint,
    save_weight_checkpoint,
)
from tools.training.config_builder import build_s2_vits_config
from tools.training.data_helpers import SingleGPUBucketSampler
from tools.training.device import (
    configure_torch_backends,
    get_device,
    move_batch_to_device,
)
from tools.training.logging_utils import (
    plot_spectrogram_to_numpy,
    setup_training_logger,
    summarize,
)
from tools.training.loop import TrainingState, backward_and_step, run_epochs
from tools.training.sample_split import fill_to_minimum, split_validation
from tools.training.sovits_validation import vits_validation_loss

logging.getLogger("matplotlib").setLevel(logging.INFO)
logging.getLogger("h5py").setLevel(logging.INFO)
logging.getLogger("numba").setLevel(logging.INFO)

configure_torch_backends()

_BUCKET_BOUNDARIES = [
    32, 300, 400, 500, 600, 700, 800, 900,
    1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900,
]


def train(hps):
    device = get_device()

    setup_training_logger(hps.data.exp_dir)
    logger.info(hps)
    writer = SummaryWriter(log_dir=hps.s2_ckpt_dir)
    torch.manual_seed(hps.train.seed)

    is_pro = _is_pro(hps)
    train_samples, val_samples = split_validation(
        load_speech_samples(hps.data.exp_dir, hps.data.sampling_rate, hps.data.hop_length, with_sv=is_pro),
        hps.early_stopping.val_ratio, hps.train.seed,
    )
    train_dataset = TextAudioSpeakerLoader(hps.data, fill_to_minimum(train_samples), with_sv=is_pro)
    val_dataset = TextAudioSpeakerLoader(hps.data, val_samples, with_sv=is_pro)
    train_sampler = SingleGPUBucketSampler(
        train_dataset,
        hps.train.batch_size,
        _BUCKET_BOUNDARIES,
        shuffle=True,
    )
    collate_fn = TextAudioSpeakerCollate(version=hps.model.version)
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
    ).to(device)

    net_d = MultiPeriodDiscriminator(
        hps.model.use_spectral_norm, version=hps.model.version,
    ).to(device)

    for name, param in net_g.named_parameters():
        if not param.requires_grad:
            logger.debug("{} not requires_grad", name)

    te_p = list(map(id, net_g.enc_p.text_embedding.parameters()))
    et_p = list(map(id, net_g.enc_p.encoder_text.parameters()))
    mrte_p = list(map(id, net_g.enc_p.mrte.parameters()))
    base_params = filter(
        lambda p: id(p) not in te_p + et_p + mrte_p and p.requires_grad,
        net_g.parameters(),
    )

    optim_g = torch.optim.AdamW(
        [
            {"params": base_params, "lr": hps.train.learning_rate},
            {"params": net_g.enc_p.text_embedding.parameters(), "lr": hps.train.learning_rate * hps.train.text_low_lr_rate},
            {"params": net_g.enc_p.encoder_text.parameters(), "lr": hps.train.learning_rate * hps.train.text_low_lr_rate},
            {"params": net_g.enc_p.mrte.parameters(), "lr": hps.train.learning_rate * hps.train.text_low_lr_rate},
        ],
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )

    start_epoch, global_step = resume_or_load_pretrained(
        ckpt_dir=hps.s2_ckpt_dir,
        model=net_g,
        optimizer=optim_g,
        pretrained_path=hps.train.pretrained_s2G if hps.train.pretrained_s2G else None,
        train_loader_len=len(train_loader),
        ckpt_pattern="G_*.pth",
        discriminator=net_d,
        optim_d=optim_d,
        pretrained_d_path=hps.train.pretrained_s2D if hps.train.pretrained_s2D else None,
    )
    state = TrainingState(global_step=global_step, epoch=start_epoch)

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=hps.train.lr_decay, last_epoch=-1)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=hps.train.lr_decay, last_epoch=-1)
    for _ in range(start_epoch):
        scheduler_g.step()
        scheduler_d.step()

    scaler = GradScaler(init_scale=hps.train.grad_scale_init, enabled=hps.train.fp16_run)

    def train_epoch(epoch: int) -> None:
        state.epoch = epoch
        _train_one_epoch(
            epoch, hps, net_g, net_d, optim_g, optim_d,
            scaler, train_loader, writer, state, device,
        )
        scheduler_g.step()
        scheduler_d.step()

    def validate() -> float:
        loss = vits_validation_loss(net_g, val_dataset, hps, device)
        writer.add_scalar("loss/val", loss, state.global_step)
        return loss

    def save_weight(epoch: int) -> str:
        return save_weight_checkpoint(
            net_g.state_dict(), f"{hps.name}_e{epoch}_s{state.global_step}", epoch, state.global_step, hps,
        )

    def save_resume_point(epoch: int) -> None:
        save_latest_checkpoint(net_g, optim_g, hps.train.learning_rate, epoch, hps.s2_ckpt_dir, prefix="G")
        save_latest_checkpoint(net_d, optim_d, hps.train.learning_rate, epoch, hps.s2_ckpt_dir, prefix="D")

    run_epochs(
        start_epoch, hps.train,
        BestWeightKeeper(hps.s2_ckpt_dir, hps.early_stopping.patience, resumed=start_epoch > 1),
        train_epoch=train_epoch, validate=validate, save_weight=save_weight, save_resume_point=save_resume_point,
    )


def _is_pro(hps) -> bool:
    return hps.model.version in SPEAKER_EMBEDDING_VERSIONS


def _train_one_epoch(epoch, hps, net_g, net_d, optim_g, optim_d, scaler, train_loader, writer, state, device):
    train_loader.batch_sampler.set_epoch(epoch)
    is_pro = _is_pro(hps)

    net_g.train()
    net_d.train()

    for batch_idx, data in enumerate(tqdm(train_loader)):
        data = move_batch_to_device(data, device)

        if is_pro:
            ssl, ssl_lengths, spec, spec_lengths, y, y_lengths, text, text_lengths, sv_emb = data
        else:
            ssl, ssl_lengths, spec, spec_lengths, y, y_lengths, text, text_lengths = data

        ssl = ssl.detach()

        with autocast(enabled=hps.train.fp16_run):
            if is_pro:
                (y_hat, kl_ssl, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), stats_ssl) = net_g(
                    ssl, spec, spec_lengths, text, text_lengths, sv_emb,
                )
            else:
                (y_hat, kl_ssl, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), stats_ssl) = net_g(
                    ssl, spec, spec_lengths, text, text_lengths,
                )

            mel = spec_to_mel_torch(
                spec, hps.data.filter_length, hps.data.n_mel_channels,
                hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
            )
            y_mel = commons.slice_segments(mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
            y_hat_mel = mel_spectrogram_torch(
                y_hat.squeeze(1), hps.data.filter_length, hps.data.n_mel_channels,
                hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                hps.data.mel_fmin, hps.data.mel_fmax,
            )
            y = commons.slice_segments(y, ids_slice * hps.data.hop_length, hps.train.segment_size)

            y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
            with autocast(enabled=False):
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(y_d_hat_r, y_d_hat_g)
                loss_disc_all = loss_disc

        grad_norm_d = backward_and_step(loss_disc_all, optim_d, scaler, net_d.parameters())

        with autocast(enabled=hps.train.fp16_run):
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
            with autocast(enabled=False):
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, losses_gen = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + kl_ssl * 1 + loss_kl

        grad_norm_g = backward_and_step(loss_gen_all, optim_g, scaler, net_g.parameters())
        scaler.update()

        if state.global_step % hps.train.log_interval == 0:
            lr = optim_g.param_groups[0]["lr"]
            losses = [loss_disc, loss_gen, loss_fm, loss_mel, kl_ssl, loss_kl]
            logger.info("Train Epoch: {} [{:.0f}%]".format(epoch, 100.0 * batch_idx / len(train_loader)))
            logger.info([x.item() for x in losses] + [state.global_step, lr])

            scalar_dict = {
                "loss/g/total": loss_gen_all, "loss/d/total": loss_disc_all,
                "learning_rate": lr, "grad_norm_d": grad_norm_d, "grad_norm_g": grad_norm_g,
            }
            scalar_dict.update({
                "loss/g/fm": loss_fm, "loss/g/mel": loss_mel,
                "loss/g/kl_ssl": kl_ssl, "loss/g/kl": loss_kl,
            })
            image_dict = None
            try:
                image_dict = {
                    "slice/mel_org": plot_spectrogram_to_numpy(y_mel[0].data.cpu().numpy()),
                    "slice/mel_gen": plot_spectrogram_to_numpy(y_hat_mel[0].data.cpu().numpy()),
                    "all/mel": plot_spectrogram_to_numpy(mel[0].data.cpu().numpy()),
                    "all/stats_ssl": plot_spectrogram_to_numpy(stats_ssl[0].data.cpu().numpy()),
                }
            except Exception:
                pass
            if image_dict:
                summarize(writer=writer, global_step=state.global_step, images=image_dict, scalars=scalar_dict)
            else:
                summarize(writer=writer, global_step=state.global_step, scalars=scalar_dict)

        state.global_step += 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SoVITS (VITS) 모델 학습")
    parser.add_argument("--voice-dir", default=None, help="캐릭터 음성 폴더 (예: data/voice/lunabi)")
    parser.add_argument(
        "-c", "--config", default=None,
        help="JSON 설정 파일 경로 (--voice-dir 미지정 시 사용)",
    )
    parser.add_argument("--version", default="v2Pro", help="모델 버전 (기본: v2Pro)")
    parser.add_argument("--epochs", type=int, default=None, help="최대 에포크 수 (검증 loss 가 더 낮아지지 않으면 먼저 멈춤)")
    parser.add_argument("--batch-size", type=int, default=None, help="배치 크기")
    parser.add_argument("--save-every-epoch", type=int, default=None, help="이어서 학습할 지점의 저장 주기")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.voice_dir:
        config_path = build_s2_vits_config(
            args.voice_dir,
            version=args.version or "v2Pro",
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_every_epoch=args.save_every_epoch,
        )
    elif args.config:
        config_path = args.config
    else:
        logger.error("--voice-dir 또는 -c/--config 중 하나를 지정하세요.")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = json.loads(f.read())
    hps = utils.HParams(**config)

    gpu_numbers = getattr(hps.train, "gpu_numbers", "0")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_numbers.replace("-", ",")

    os.makedirs(hps.s2_ckpt_dir, exist_ok=True)
    config_save_path = os.path.join(hps.s2_ckpt_dir, "config.json")
    with open(config_save_path, "w") as f:
        f.write(json.dumps(config, indent=2, ensure_ascii=False))

    train(hps)
