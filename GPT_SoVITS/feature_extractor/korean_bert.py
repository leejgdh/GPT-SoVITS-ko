from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer

from tools.utils.download import ensure_dir

BERT_REPOS = {"klue-roberta-large": "klue/roberta-large"}
_PRETRAINED_DIR = "GPT_SoVITS/pretrained_models"
_MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
]
FEATURE_DIM = 1024
_FEATURE_LAYER = -3


class KoreanBert:
    def __init__(self, name: str, device: torch.device | str, *, is_half: bool) -> None:
        if name not in BERT_REPOS:
            raise ValueError(f"지원하지 않는 BERT: {name} (지원: {', '.join(BERT_REPOS)})")
        model_path = ensure_dir(f"{_PRETRAINED_DIR}/{name}", BERT_REPOS[name], allow_patterns=_MODEL_FILES)
        self.name = name
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        dtype = torch.float16 if is_half else torch.float32
        self._model = AutoModel.from_pretrained(model_path, dtype=dtype, add_pooling_layer=False).eval().to(device)
        if self._model.config.hidden_size != FEATURE_DIM:
            raise ValueError(f"BERT hidden_size 는 {FEATURE_DIM} 이어야 함: {self._model.config.hidden_size}")

    @torch.inference_mode()
    def extract(self, text: str, word2ph: list[int]) -> torch.Tensor:
        if len(text) != len(word2ph):
            raise ValueError(f"글자 수와 word2ph 길이가 다름: {len(text)} != {len(word2ph)}")
        encoded = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = encoded.pop("offset_mapping")[0].tolist()
        inputs = {
            "input_ids": encoded["input_ids"].to(self._device),
            "attention_mask": encoded["attention_mask"].to(self._device),
        }
        hidden = self._model(**inputs, output_hidden_states=True).hidden_states[_FEATURE_LAYER][0]
        char_to_token = [0] * len(text)
        for token_index, (start, end) in enumerate(offsets):
            for char_index in range(start, end):
                char_to_token[char_index] = token_index
        for char_index in range(1, len(text)):
            if char_to_token[char_index] == 0:
                char_to_token[char_index] = char_to_token[char_index - 1]
        token_index = torch.tensor(char_to_token, device=hidden.device)
        repeats = torch.tensor(word2ph, device=hidden.device)
        return hidden[token_index.repeat_interleave(repeats)].T.float()
