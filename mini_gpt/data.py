"""Dataset helpers: encode the corpus once, then sample random training windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from mini_gpt.tokenizer import CharTokenizer


class CharDataset(Dataset):
    """Random (input, target) pairs where the target is the input shifted by one."""

    def __init__(self, tokens: np.ndarray, block_size: int, seed: int | None = None) -> None:
        if len(tokens) <= block_size + 1:
            raise ValueError(
                f"corpus has {len(tokens)} tokens, need more than block_size+1={block_size + 1}"
            )
        self.tokens = tokens.astype(np.int64)
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = int(index)
        chunk = self.tokens[i : i + self.block_size + 1]
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y

    def random_batch(
        self, batch_size: int, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast sampling used by the training loop (no DataLoader overhead)."""
        starts = self.rng.integers(0, len(self.tokens) - self.block_size - 1, size=batch_size)
        x = np.stack([self.tokens[i : i + self.block_size] for i in starts])
        y = np.stack([self.tokens[i + 1 : i + 1 + self.block_size] for i in starts])
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


def load_corpus(
    path: str | Path,
    block_size: int,
    val_fraction: float = 0.1,
    seed: int = 1337,
    tokenizer: object | None = None,
) -> tuple[CharDataset, CharDataset, object]:
    """Split a text file into train/validation token windows.

    Pass a trained tokenizer (character-level or BPE) to reuse its vocabulary;
    without one, a character-level tokenizer is built from the file.
    """
    text = Path(path).read_text(encoding="utf-8")
    if tokenizer is None:
        tokenizer = CharTokenizer.from_text(text)
    tokens = np.array(tokenizer.encode(text), dtype=np.int64)
    split = int(len(tokens) * (1.0 - val_fraction))
    train = CharDataset(tokens[:split], block_size, seed=seed)
    val = CharDataset(tokens[split:], block_size, seed=seed + 1)
    return train, val, tokenizer
