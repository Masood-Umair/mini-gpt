"""A byte-level BPE tokenizer, trained on the corpus itself.

Why: a character-level vocabulary spends one token per character, so a
256-token context only covers ~45 words. Byte-pair encoding merges frequent
pairs first, so the same context holds 3-4x more text and every gradient step
sees more language.

The trainer follows the classic word-frequency algorithm: split the corpus
into words, keep a frequency per distinct word, and incrementally update pair
counts as merges are learned, which keeps training fast on a 15 MB corpus.

Decoding is lossless: the base vocabulary is the 256 byte values, so any
UTF-8 text can be encoded and every id maps back to a byte string.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, List

# GPT-2 style pre-tokenisation: contractions, words with a leading space,
# numbers, punctuation runs, and whitespace become separate chunks.
PRETOKEN = re.compile(
    r"""'[sdmt]|'ll|'ve|'re|'[A-Za-z]+| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"""
)


class BPETokenizer:
    """Byte-level byte-pair encoding with the same interface as CharTokenizer."""

    def __init__(
        self, merges: list[tuple[int, int]] | None = None, digit_split: bool = False
    ) -> None:
        self.merges: list[tuple[int, int]] = list(merges or [])
        # When set, every digit is its own token. BPE trained on prose glues
        # "48" into one token, which makes arithmetic a 90x90 lookup table;
        # splitting digits turns it back into a positional algorithm.
        self.digit_split = bool(digit_split)
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        self.ranks: dict[tuple[int, int], int] = {}
        for index, (left, right) in enumerate(self.merges):
            self.ranks[(left, right)] = index
            self.vocab.append(self.vocab[left] + self.vocab[right])
        self._cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # -------------------------------------------------------------- training

    @classmethod
    def train(cls, text: str, vocab_size: int = 4096) -> "BPETokenizer":
        """Learn vocab_size - 256 merges from text."""
        counts = Counter(PRETOKEN.findall(text))
        splits: dict[str, list[int]] = {chunk: list(chunk.encode("utf-8")) for chunk in counts}

        pair_counts: Counter = Counter()
        where: dict[tuple[int, int], set[str]] = defaultdict(set)
        for chunk, freq in counts.items():
            seq = splits[chunk]
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += freq
                where[pair].add(chunk)

        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < vocab_size and pair_counts:
            pair = max(pair_counts, key=lambda pr: (pair_counts[pr], pr))
            if pair_counts[pair] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(pair)

            for chunk in list(where.get(pair, ())):
                seq = splits[chunk]
                freq = counts[chunk]
                for i in range(len(seq) - 1):
                    current = (seq[i], seq[i + 1])
                    pair_counts[current] -= freq
                    if pair_counts[current] <= 0:
                        pair_counts.pop(current, None)

                merged: list[int] = []
                i = 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                splits[chunk] = merged

                for i in range(len(merged) - 1):
                    current = (merged[i], merged[i + 1])
                    pair_counts[current] += freq
                    where[current].add(chunk)

            where.pop(pair, None)
            pair_counts.pop(pair, None)

        return cls(merges)

    # -------------------------------------------------------------- encoding

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        if len(ids) < 2:
            return ids
        while True:
            best_rank = None
            best_index = -1
            for i in range(len(ids) - 1):
                rank = self.ranks.get((ids[i], ids[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = i
            if best_index < 0:
                return ids
            ids[best_index : best_index + 2] = [256 + best_rank]

    def set_digit_split(self, enabled: bool = True) -> None:
        """Toggle digit-aligned tokenisation and drop the memoised chunks."""
        self.digit_split = bool(enabled)
        self._cache.clear()

    def _chunks(self, text: str) -> list[str]:
        chunks = PRETOKEN.findall(text)
        if not self.digit_split:
            return chunks
        pieces: list[str] = []
        for chunk in chunks:
            if not any(character.isdigit() for character in chunk):
                pieces.append(chunk)
                continue
            buffer = ""
            for character in chunk:
                if character.isdigit():
                    if buffer:
                        pieces.append(buffer)
                        buffer = ""
                    pieces.append(character)
                else:
                    buffer += character
            if buffer:
                pieces.append(buffer)
        return pieces

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for chunk in self._chunks(text):
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk)
                if len(self._cache) < 200_000:
                    self._cache[chunk] = cached
            out.extend(cached)
        return out

    def decode(self, ids: Iterable[int]) -> str:
        data = b"".join(self.vocab[int(i)] for i in ids)
        return data.decode("utf-8", errors="replace")

    # ----------------------------------------------------------- persistence

    def state(self) -> dict:
        return {"type": "bpe", "merges": [[a, b] for a, b in self.merges],
                "digit_split": self.digit_split}

    @classmethod
    def from_state(cls, state: dict, digit_split: bool | None = None) -> "BPETokenizer":
        if state.get("type") != "bpe":
            raise ValueError(f"unsupported tokenizer state: {state.get('type')!r}")
        split = state.get("digit_split", False) if digit_split is None else digit_split
        return cls([(int(a), int(b)) for a, b in state["merges"]], digit_split=split)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


def tokenizer_from_state(state: dict):
    """Rebuild whichever tokenizer a checkpoint stored."""
    from mini_gpt.tokenizer import CharTokenizer

    if state.get("type") == "bpe":
        return BPETokenizer.from_state(state)
    return CharTokenizer(state["chars"])