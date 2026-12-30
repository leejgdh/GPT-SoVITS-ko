from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from src.config.config import VoiceCheckerConfig as Config
from vc.dataset import AudioQualityDataset
from vc.transforms import AudioAugmentation, MelSpectrogramTransform
from vc.model import AudioQualityCNN


def _detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_training(
    config: Config,
    data_dir: Path,
    labels_file: Path,
    model_path: Path,
) -> None:
    tc = config.training
    ac = config.augmentation

    torch.manual_seed(tc.seed)
    device = _detect_device()
    logger.info("디바이스: {}", device)

    transform = MelSpectrogramTransform(config.audio)
    augmentation = AudioAugmentation(ac) if ac.enabled else None

    full_dataset = AudioQualityDataset(
        data_dir, labels_file, transform,
        augmentation=None,
        oversample_minority=1,
    )

    if len(full_dataset) == 0:
        logger.error("라벨된 데이터가 없습니다. 먼저 라벨링을 수행하세요.")
        sys.exit(1)

    labels = [s[1] for s in full_dataset.samples]
    indices = list(range(len(full_dataset)))

    train_idx, val_idx = train_test_split(
        indices, test_size=tc.val_ratio,
        stratify=labels, random_state=tc.seed,
    )

    train_dataset = AudioQualityDataset(
        data_dir, labels_file, transform,
        augmentation=augmentation,
        oversample_minority=ac.minority_oversample if ac.enabled else 1,
    )

    val_subset = Subset(full_dataset, val_idx)

    train_loader = DataLoader(
        train_dataset, batch_size=tc.batch_size,
        shuffle=True, num_workers=0, drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=tc.batch_size,
        shuffle=False, num_workers=0,
    )

    model = AudioQualityCNN().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info("모델 파라미터: {:,}", param_count)

    good_count = sum(1 for _, l in full_dataset.samples if l == 0)
    bad_count = sum(1 for _, l in full_dataset.samples if l == 1)
    pos_weight = torch.tensor([good_count / max(bad_count, 1)], device=device)
    logger.info("클래스 비율: good {} / bad {} (pos_weight={:.2f})", good_count, bad_count, pos_weight.item())

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=tc.learning_rate,
        weight_decay=tc.weight_decay,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, tc.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for mel, label in train_loader:
            mel = mel.to(device)
            label = label.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            logits = model(mel)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * mel.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == label).sum().item()
            train_total += mel.size(0)

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for mel, label in val_loader:
                mel = mel.to(device)
                label = label.float().unsqueeze(1).to(device)

                logits = model(mel)
                loss = criterion(logits, label)

                val_loss += loss.item() * mel.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == label).sum().item()
                val_total += mel.size(0)

                all_preds.extend(preds.cpu().int().flatten().tolist())
                all_labels.extend(label.cpu().int().flatten().tolist())

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        logger.info(
            "Epoch {}/{}: train_loss={:.4f} train_acc={:.3f} | val_loss={:.4f} val_acc={:.3f}",
            epoch, tc.epochs, train_loss, train_acc, val_loss, val_acc,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": {
                    "n_mels": config.audio.n_mels,
                    "target_length": config.audio.target_length,
                    "sample_rate": config.audio.sample_rate,
                    "n_fft": config.audio.n_fft,
                    "hop_length": config.audio.hop_length,
                },
                "val_acc": val_acc,
                "epoch": epoch,
            }, model_path)
            logger.info("  → best 모델 저장 (val_loss={:.4f})", val_loss)
        else:
            patience_counter += 1
            if patience_counter >= tc.early_stop_patience:
                logger.info("Early stopping (patience={})", tc.early_stop_patience)
                break

    if all_labels:
        report = classification_report(
            all_labels, all_preds,
            target_names=["good", "bad"],
            zero_division=0,
        )
        logger.info("최종 분류 리포트:\n{}", report)

    logger.info("학습 완료 → {}", model_path)
