from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from module.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from torch.cuda.amp import autocast
from torch.nn import functional as F

from tools.training.device import move_batch_to_device

_VITS_REPEATS = 4
_CFM_REPEATS = 16


@contextmanager
def _evaluating(model: torch.nn.Module, seed: int) -> Iterator[None]:
    python_state = random.getstate()
    model.eval()
    try:
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(seed)
            random.seed(seed)
            yield
    finally:
        random.setstate(python_state)
        model.train()


def vits_validation_loss(net_g, dataset, hps, device: torch.device) -> float:
    data = hps.data
    losses = []
    with _evaluating(net_g, hps.train.seed):
        for index in range(len(dataset)):
            ssl, spec, _, text, *sv_emb = (feature.to(device) for feature in dataset[index])
            codes = net_g.extract_latent(ssl.float())
            target = spec_to_mel_torch(
                spec.unsqueeze(0), data.filter_length, data.n_mel_channels, data.sampling_rate,
                data.mel_fmin, data.mel_fmax,
            )
            for _ in range(_VITS_REPEATS):
                wav = net_g.decode(
                    codes, text.long().unsqueeze(0), [spec.unsqueeze(0)], sv_emb=[sv.float() for sv in sv_emb],
                )
                mel = mel_spectrogram_torch(
                    wav.squeeze(1).float(), data.filter_length, data.n_mel_channels, data.sampling_rate,
                    data.hop_length, data.win_length, data.mel_fmin, data.mel_fmax,
                )
                frames = min(mel.shape[-1], target.shape[-1])
                losses.append(F.l1_loss(mel[..., :frames], target[..., :frames]).item())
    return sum(losses) / len(losses)


def cfm_validation_loss(net_g, dataset, collate, hps, device: torch.device) -> float:
    losses = []
    with _evaluating(net_g, hps.train.seed), autocast(enabled=hps.train.fp16_run):
        for index in range(len(dataset)):
            ssl, spec, mel, ssl_lengths, spec_lengths, text, text_lengths, mel_lengths = move_batch_to_device(
                collate([dataset[index]]), device,
            )
            for _ in range(_CFM_REPEATS):
                losses.append(net_g(
                    ssl, spec, mel, ssl_lengths, spec_lengths, text, text_lengths, mel_lengths, use_grad_ckpt=False,
                ).item())
    return sum(losses) / len(losses)
