"""Measure what sampling temperature buys and costs.

For a few prompts at a few temperatures the script reports:
  invented       words in the output that never appear in the training text
  copied run     the longest verbatim run shared with the training text,
                 bucketed to 32 / 64 / 100 / 150+ characters
  distinct-2     unique word bigrams / all word bigrams (higher = more varied)

Real held-out stories go through the same copying probe as a control: if model
output overlaps the corpus as much as genuine unseen text does, the overlap is
the dataset's formulaic style, not memorisation.

Usage:
    PYTHONPATH=. python scripts/analysis.py --data data/stories.txt
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import torch

from mini_gpt.model import GPT

PROMPTS = ["Once upon a time", "The little dog"]
TEMPERATURES = [0.6, 0.8, 1.0]
WINDOWS = [100, 64, 32]
SPLIT = 0.9


def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def longest_copied_run(text: str, corpus: str) -> int:
    """Longest run of `text` that appears verbatim in `corpus`, bucketed."""
    for window in WINDOWS:
        if len(text) < window:
            continue
        if any(text[i : i + window] in corpus for i in range(len(text) - window + 1)):
            return window
    return 0


def distinct_2(words: list[str]) -> float:
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def describe(label: str, texts: list[str], vocab: set[str], train: str) -> None:
    words = [w for text in texts for w in words_of(text)]
    invented = [w for w in words if len(w) > 2 and w not in vocab]
    share = 100 * len(invented) / max(1, len(words))
    runs = [longest_copied_run(text, train) for text in texts]
    copied = sum(1 for run in runs if run >= 32) / len(texts)
    longest = max(runs) if runs else 0
    diversity = sum(distinct_2(words_of(text)) for text in texts) / len(texts)
    print(f"| {label:<14} | {share:5.1f}% | {100 * copied:3.0f}% | {longest:3d}  | {diversity:.2f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/model.pt")
    parser.add_argument("--data", default="data/stories.txt")
    parser.add_argument("--tokens", type=int, default=160,
                        help="tokens to generate per sample")
    args = parser.parse_args()

    corpus = Path(args.data).read_text(encoding="utf-8")
    cut = int(len(corpus) * SPLIT)
    train, held_out = corpus[:cut], corpus[cut:]
    vocab = set(words_of(train))

    model, tokenizer, device = GPT.from_checkpoint(args.checkpoint)
    print(f"checkpoint : {args.checkpoint} ({model.num_parameters(exclude_positions=True) / 1e6:.2f}M params, {device})")
    print(f"train text : {len(train):,} chars, {len(vocab):,} distinct words")
    print()
    print("| source         | invented | copy 32+ | run  | distinct-2 |")
    print("|---|---|---|---|---|")

    for temperature in TEMPERATURES:
        samples: list[str] = []
        for i, prompt in enumerate(PROMPTS):
            torch.manual_seed(1000 + i)
            idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            out = model.generate(idx, args.tokens, temperature=temperature, top_k=40)
            samples.append(tokenizer.decode(out[0].tolist())[len(prompt) :])
        describe(f"model t={temperature:.1f}", samples, vocab, train)

    rng = random.Random(0)
    excerpts = []
    for _ in range(len(PROMPTS) * 3):
        start = rng.randrange(0, len(held_out) - 640)
        excerpts.append(held_out[start : start + 640])
    describe("real held-out", excerpts, vocab, train)

    print()
    torch.manual_seed(1000)
    idx = torch.tensor([tokenizer.encode(PROMPTS[0])], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, temperature=0.8, top_k=40)
    print("sample at 0.8:")
    print("  " + tokenizer.decode(out[0].tolist())[:320].replace("\n", " "))


if __name__ == "__main__":
    main()