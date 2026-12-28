"""Verified offline MiniLM embedding adapter. Lexical search has no ML dependencies."""

from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from threading import Lock
from typing import Protocol

from app.vault.config import VaultSettings

MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHTS = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
}


class Encoder(Protocol):
    revision: str
    dimension: int
    window: int

    def offsets(self, text: str) -> list[tuple[int, int]]: ...
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def queries(self, texts: list[str]) -> list[list[float]]: ...


def unit_vector(values: list[float]) -> list[float]:
    if len(values) != 384 or not all(isfinite(x) for x in values):
        raise ValueError("Invalid vector or dimension")
    norm = sqrt(sum(x * x for x in values))
    if not isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid vector norm")
    return [x / norm for x in values]


class MiniLM:
    revision = "all-MiniLM-L6-v2@" + MODEL_REVISION
    dimension = 384
    window = 256

    def __init__(self, path: Path):
        for name, expected in WEIGHTS.items():
            with (path / name).open("rb") as stream:
                digest = sha256()
                for part in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(part)
                if digest.hexdigest() != expected:
                    raise ValueError("Encoder file differs from the pinned revision")
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from transformers import BertConfig, BertModel

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.lock = Lock()
        self.model = BertModel(BertConfig.from_json_file(str(path / "config.json")))
        state = load_file(str(path / "model.safetensors"), device="cpu")
        state.pop("embeddings.position_ids", None)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def offsets(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).offsets

    def documents(self, texts):
        import torch

        if not texts:
            return []
        encoded = [self.tokenizer.encode(text).ids for text in texts]
        width = max(map(len, encoded))
        if width > self.window or any(len(row) <= 2 for row in encoded):
            raise ValueError("Encoder requires complete nonempty inputs within its window")
        with self.lock, torch.inference_mode():
            ids = torch.tensor([row + [0] * (width - len(row)) for row in encoded], dtype=torch.long)
            mask = ids.ne(0).long()
            states = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            return [unit_vector(row) for row in pooled.tolist()]

    def queries(self, texts):
        # The pinned model uses the same representation on both sides.
        return self.documents(texts)


def load_encoder(policy: VaultSettings) -> Encoder | None:
    path = policy.local_encoder_directory()
    if path is None:
        return None
    try:
        return MiniLM(path)
    except (OSError, ImportError, ValueError, RuntimeError):
        return None
