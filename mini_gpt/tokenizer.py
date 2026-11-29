"""A character-level tokenizer.

Character-level is the simplest tokenizer that still works: every distinct
character in the training text becomes one integer id. It keeps the whole
pipeline dependency-free, which makes it easy to see exactly what the model
sees at every step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List


class CharTokenizer:
    """Maps characters to contiguous integer ids and back."""

    def __init__(self, chars: Iterable[str]) -> None:
        self.chars: List[str] = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        if len(self.chars) == 0:
            raise ValueError("tokenizer needs at least one character")

    def __len__(self) -> int:
        return len(self.chars)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(text)

    @classmethod
    def from_file(cls, path: str | Path) -> "CharTokenizer":
        return cls(Path(path).read_text(encoding="utf-8"))

    def encode(self, text: str) -> List[int]:
        """Encode text into ids, raising a clear error on unknown characters."""
        out: List[int] = []
        for ch in text:
            try:
                out.append(self.stoi[ch])
            except KeyError as exc:
                raise KeyError(f"character {ch!r} is not in the vocabulary") from exc
        return out

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def state(self) -> dict:
        """Serialisable description, stored inside checkpoints."""
        return {"type": "char", "chars": self.chars}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        if meta.get("type") != "char":
            raise ValueError(f"unsupported tokenizer type: {meta.get('type')!r}")
        return cls(meta["chars"])
