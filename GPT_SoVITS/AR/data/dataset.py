from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from AR.data.samples import SEMANTIC_HZ, SemanticSample


def batch_sequences(sequences: List[np.array], axis: int = 0, pad_value: int = 0):
    seq = sequences[0]
    ndim = seq.ndim
    if axis < 0:
        axis += ndim
    dtype = seq.dtype
    pad_value = dtype.type(pad_value)
    seq_lengths = [seq.shape[axis] for seq in sequences]
    max_length = np.max(seq_lengths)

    padded_sequences = []
    for seq, length in zip(sequences, seq_lengths):
        padding = [(0, 0)] * axis + [(0, max_length - length)] + [(0, 0)] * (ndim - axis - 1)
        padded_seq = np.pad(seq, padding, mode="constant", constant_values=pad_value)
        padded_sequences.append(padded_seq)
    batch = np.stack(padded_sequences)
    return batch


class Text2SemanticDataset(Dataset):
    def __init__(self, samples: list[SemanticSample], pad_val: int, bert_dir: str | None = None) -> None:
        super().__init__()
        self.samples = samples
        self.PAD: int = pad_val
        self.bert_dir = bert_dir
        self.bert_items = self._find_bert_items()

    def _find_bert_items(self) -> frozenset[str]:
        if self.bert_dir is None:
            return frozenset()
        names = {sample.name for sample in self.samples}
        found = frozenset(name for name in names if os.path.exists(os.path.join(self.bert_dir, f"{name}.pt")))
        logger.info("BERT 특징 사용: {} / {}개", len(found), len(names))
        return found

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        bert_feature = None
        if sample.name in self.bert_items:
            bert_feature = torch.load(os.path.join(self.bert_dir, f"{sample.name}.pt"), map_location="cpu")

        return {
            "bert_feature": bert_feature,
            "idx": idx,
            "phoneme_ids": sample.phoneme_ids,
            "phoneme_ids_len": len(sample.phoneme_ids),
            "semantic_ids": sample.semantic_ids,
            "semantic_ids_len": len(sample.semantic_ids),
        }

    def get_sample_length(self, idx: int):
        return 1.0 * len(self.samples[idx].semantic_ids) / SEMANTIC_HZ

    def collate(self, examples: List[Dict]) -> Dict:
        sample_index: List[int] = []
        phoneme_ids: List[torch.Tensor] = []
        phoneme_ids_lens: List[int] = []
        semantic_ids: List[torch.Tensor] = []
        semantic_ids_lens: List[int] = []

        for item in examples:
            sample_index.append(item["idx"])
            phoneme_ids.append(np.array(item["phoneme_ids"], dtype=np.int64))
            semantic_ids.append(np.array(item["semantic_ids"], dtype=np.int64))
            phoneme_ids_lens.append(item["phoneme_ids_len"])
            semantic_ids_lens.append(item["semantic_ids_len"])

        phoneme_ids = batch_sequences(phoneme_ids)
        semantic_ids = batch_sequences(semantic_ids, pad_value=self.PAD)

        phoneme_ids = torch.tensor(phoneme_ids)
        semantic_ids = torch.tensor(semantic_ids)
        phoneme_ids_lens = torch.tensor(phoneme_ids_lens)
        semantic_ids_lens = torch.tensor(semantic_ids_lens)

        bert_padded = torch.zeros(len(examples), 1024, max(phoneme_ids_lens))
        for index, item in enumerate(examples):
            if item["bert_feature"] is not None:
                bert_padded[index, :, : item["phoneme_ids_len"]] = item["bert_feature"]

        return {
            "ids": sample_index,
            "phoneme_ids": phoneme_ids,
            "phoneme_ids_len": phoneme_ids_lens,
            "semantic_ids": semantic_ids,
            "semantic_ids_len": semantic_ids_lens,
            "bert_feature": bert_padded,
        }
