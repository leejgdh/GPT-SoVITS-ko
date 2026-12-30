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
        encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        hidden = self._hidden_states(encoded["input_ids"])
        char_to_token = [0] * len(text)
        for token_index, (start, end) in enumerate(encoded["offset_mapping"], start=1):
            for char_index in range(start, end):
                char_to_token[char_index] = token_index
        for char_index in range(1, len(text)):
            if char_to_token[char_index] == 0:
                char_to_token[char_index] = char_to_token[char_index - 1]
        token_index = torch.tensor(char_to_token, device=hidden.device)
        repeats = torch.tensor(word2ph, device=hidden.device)
        return hidden[token_index.repeat_interleave(repeats)].T.float()

    def _hidden_states(self, token_ids: list[int]) -> torch.Tensor:
        window = self._tokenizer.model_max_length - self._tokenizer.num_special_tokens_to_add()
        states = [self._encode(token_ids[i : i + window]) for i in range(0, max(len(token_ids), 1), window)]
        return torch.cat([states[0][:1], *(state[1:-1] for state in states)])

    def _encode(self, token_ids: list[int]) -> torch.Tensor:
        input_ids = torch.tensor([[self._tokenizer.cls_token_id, *token_ids, self._tokenizer.sep_token_id]], device=self._device)
        output = self._model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), output_hidden_states=True)
        return output.hidden_states[_FEATURE_LAYER][0]
