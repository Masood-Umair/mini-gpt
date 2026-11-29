"""Measure how well a checkpoint does arithmetic, by exact match.

The model is asked in the format it was trained on and decoded greedily, so a
score here is the model computing, not sampling luck:

    Q: 47 + 58 = ?
    A: 105

Problems are generated with the same functions as the training data, freshly
for each run. With ~810k possible three-digit sums and 60k training examples,
roughly 7% of held-out three-digit questions will have been seen by chance, so
treat single-digit buckets as the cleanest signal.

    python scripts/eval_math.py --checkpoint artifacts/math/checkpoints/model.pt
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mini_gpt.model import GPT  # noqa: E402
from scripts.build_math_data import (  # noqa: E402
    add_example,
    compare_example,
    mul_example,
    sub_example,
)


def parse_question(text: str) -> tuple[str, str]:
    """Split a training example into its question and expected answer."""
    question, _, answer = text.partition("\nA: ")
    return question.removeprefix("Q: ").strip(), answer.strip()


def solve(model: GPT, tokenizer, question: str, device: str) -> str:
    prompt = f"Q: {question}\nA:"
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    pieces: list[str] = []
    with torch.no_grad():
        for token in model.generate_stream(idx, 16, temperature=1.0, top_k=1):
            piece = tokenizer.decode([int(token.item())])
            if "\n" in piece:
                break
            pieces.append(piece)
    return "".join(pieces).strip()


def make_bucket(name: str, rng: random.Random) -> tuple[str, str]:
    if name == "add1":
        return add_example(rng, 1)
    if name == "add2":
        return add_example(rng, 2)
    if name == "add3":
        return add_example(rng, 3)
    if name == "sub2":
        return sub_example(rng, 2)
    if name == "sub3":
        return sub_example(rng, 3)
    if name == "mul":
        return mul_example(rng)
    if name == "compare":
        return compare_example(rng)
    raise ValueError(name)


BUCKETS = ["add1", "add2", "add3", "sub2", "sub3", "mul", "compare"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/math/checkpoints/model.pt")
    parser.add_argument("--per-bucket", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1066)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    model, tokenizer, device = GPT.from_checkpoint(args.checkpoint, device=args.device)
    meta = getattr(model, "checkpoint_meta", {})
    print(f"checkpoint : {args.checkpoint}")
    if meta.get("val_loss") is not None:
        print(f"val loss   : {meta['val_loss']:.4f} @ iter {meta.get('iter', '?')}")

    totals = [0, 0]
    rows: list[tuple[str, int, int]] = []
    failures: list[tuple[str, str, str]] = []
    for bucket in BUCKETS:
        rng = random.Random(f"{args.seed}-{bucket}")
        correct = 0
        for _ in range(args.per_bucket):
            example, _kind = make_bucket(bucket, rng)
            question, expected = parse_question(example)
            got = solve(model, tokenizer, question, device)
            if got == expected:
                correct += 1
            elif len(failures) < 6:
                failures.append((bucket, question, got or "<empty>", expected))
        rows.append((bucket, correct, args.per_bucket))
        totals[0] += correct
        totals[1] += args.per_bucket
        print(f"{bucket:<8} {correct:>3}/{args.per_bucket:<3} {100 * correct / args.per_bucket:5.1f}%", flush=True)

    print()
    print(f"{totals[0]}/{totals[1]} correct overall ({100 * totals[0] / totals[1]:.1f}%)")
    if failures:
        print("\nfailures")
        for bucket, question, got, expected in failures:
            print(f"  [{bucket}] {question} -> {got!r} (expected {expected!r})")


if __name__ == "__main__":
    main()