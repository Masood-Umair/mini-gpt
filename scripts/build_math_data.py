"""Build a math curriculum and mix it with replay text from the stories corpus.

The model is small and its context is short, so the data is deliberately
narrow: arithmetic stated in words, answered in a fixed format.

    Q: 47 + 58 = ?
    A: 105

Mixing in a slice of TinyStories keeps the language side from being forgotten
(the model is fine-tuned, not retrained).

    python scripts/build_math_data.py --out data/math.txt --curriculum data/curriculum.txt
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

NAMES = ["Lily", "Ben", "Tom", "Max", "Amy", "Sam", "Mia", "Leo", "Zoe", "Anna"]
ITEMS = ["apples", "cookies", "marbles", "stickers", "books", "toys", "candies",
         "pencils", "shells", "flowers", "blocks", "cars"]
PRONOUN = {"Lily": "She", "Ben": "He", "Tom": "He", "Max": "He", "Amy": "She",
           "Sam": "He", "Mia": "She", "Leo": "He", "Zoe": "She", "Anna": "She"}


def add_example(rng: random.Random, digits: int) -> tuple[str, str]:
    a = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
    b = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
    style = rng.randrange(3)
    if style == 0:
        return f"Q: {a} + {b} = ?\nA: {a + b}", "add"
    if style == 1:
        return f"Q: What is {a} plus {b}?\nA: {a + b}", "add"
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    return (f"Q: {name} has {a} {item} and gets {b} more. How many {item} does "
            f"{PRONOUN[name].lower()} have now?\nA: {a + b}", "add_word")


def sub_example(rng: random.Random, digits: int) -> tuple[str, str]:
    a = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
    b = rng.randint(1, a)
    if rng.random() < 0.5:
        return f"Q: {a} - {b} = ?\nA: {a - b}", "sub"
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    return (f"Q: {name} has {a} {item} and gives {b} away. How many {item} are left?\n"
            f"A: {a - b}", "sub_word")


def mul_example(rng: random.Random) -> tuple[str, str]:
    a = rng.randint(2, 12)
    b = rng.randint(2, 12)
    if rng.random() < 0.5:
        return f"Q: {a} x {b} = ?\nA: {a * b}", "mul"
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    return (f"Q: {name} has {a} boxes with {b} {item} in each. How many {item} in "
            f"total?\nA: {a * b}", "mul_word")


def compare_example(rng: random.Random) -> tuple[str, str]:
    a = rng.randint(1, 999)
    b = rng.randint(1, 999)
    if a == b:
        b += 1
    return f"Q: Which is greater, {a} or {b}?\nA: {max(a, b)}", "compare"


def build_math(count: int, seed: int, focus: bool = False) -> list[str]:
    """Balanced arithmetic, or a subtraction/carry-heavy mix for a repair run."""
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(count):
        kind = rng.random()
        if focus:
            if kind < 0.45:
                text, _ = sub_example(rng, rng.choice([2, 2, 3]))
            elif kind < 0.70:
                text, _ = add_example(rng, 3)
            elif kind < 0.85:
                text, _ = add_example(rng, 2)
            elif kind < 0.95:
                text, _ = mul_example(rng)
            else:
                text, _ = compare_example(rng)
        elif kind < 0.30:
            text, _ = add_example(rng, rng.choice([1, 2, 2, 3]))
        elif kind < 0.55:
            text, _ = sub_example(rng, rng.choice([1, 2, 2, 3]))
        elif kind < 0.80:
            text, _ = mul_example(rng)
        elif kind < 0.90:
            text, _ = compare_example(rng)
        else:
            text, _ = add_example(rng, rng.choice([2, 3]))
        out.append(text)
    return out


def replay_chunks(stories: str, target_chars: int, seed: int) -> list[str]:
    """Contiguous story slices, so the model keeps seeing flowing English."""
    rng = random.Random(seed)
    chunks: list[str] = []
    taken = 0
    while taken < target_chars and len(stories) > 1200:
        start = rng.randrange(0, len(stories) - 1000)
        chunk = stories[start : start + 1000].strip()
        if len(chunk) < 600:
            continue
        chunks.append(chunk)
        taken += len(chunk)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=200_000)
    parser.add_argument("--out", default="data/math.txt")
    parser.add_argument("--curriculum", default="data/curriculum.txt")
    parser.add_argument("--stories", default="data/stories.txt")
    parser.add_argument("--replay-share", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--focus", action="store_true",
                        help="weight subtraction and three-digit carries more heavily")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    examples = build_math(args.examples, args.seed, focus=args.focus)
    rng.shuffle(examples)
    math_text = "\n\n".join(examples) + "\n\n"
    Path(args.out).write_text(math_text, encoding="utf-8")

    stories = Path(args.stories).read_text(encoding="utf-8")
    replay = replay_chunks(stories, int(len(math_text) * args.replay_share / (1 - args.replay_share)), args.seed)
    mixed = examples + replay
    rng.shuffle(mixed)
    Path(args.curriculum).write_text("\n\n".join(mixed) + "\n\n", encoding="utf-8")

    print(f"math       : {len(math_text):,} chars, {len(examples):,} examples -> {args.out}")
    print(f"replay     : {len(replay):,} chunks, {sum(len(c) for c in replay):,} chars from {args.stories}")
    print(f"curriculum : {len(math_text) + sum(len(c) for c in replay):,} chars -> {args.curriculum}")


if __name__ == "__main__":
    main()