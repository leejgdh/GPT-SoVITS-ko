import hashlib
import os
from io import BytesIO

import torch

from tools.model_versions import MODEL_VERSIONS

_HEADERS: dict[bytes, tuple[str, str, bool]] = {
    b"00": ("v1", "v1", False),
    b"01": ("v2", "v2", False),
    **{version.weight_header: ("v2", name, False) for name, version in MODEL_VERSIONS.items() if version.weight_header},
    **{version.lora_header: ("v2", name, True) for name, version in MODEL_VERSIONS.items() if version.lora_header},
}
_PRETRAINED_DIGESTS: dict[str, tuple[str, str, bool]] = {
    "dc3c97e17592963677a4a1681f30c653": ("v2", "v2", False),
    **{version.sovits_digest: ("v2", name, False) for name, version in MODEL_VERSIONS.items()},
}


def _digest_of(sovits_path: str) -> str:
    with open(sovits_path, "rb") as f:
        return hashlib.md5(f.read(8192)).hexdigest()


def get_sovits_version_from_path_fast(sovits_path: str) -> tuple[str, str, bool]:
    pretrained = _PRETRAINED_DIGESTS.get(_digest_of(sovits_path))
    if pretrained is not None:
        return pretrained

    with open(sovits_path, "rb") as f:
        header = f.read(2)
    if header != b"PK":
        return _HEADERS[header]

    size = os.path.getsize(sovits_path)
    if size < 82978 * 1024:
        return "v1", "v1", False
    if size < 700 * 1024 * 1024:
        return "v2", "v2", False
    return "v2", "v3", False


def load_sovits_new(sovits_path: str) -> dict:
    with open(sovits_path, "rb") as f:
        header = f.read(2)
        if header == b"PK":
            return torch.load(sovits_path, map_location="cpu", weights_only=False)
        return torch.load(BytesIO(b"PK" + f.read()), map_location="cpu", weights_only=False)
