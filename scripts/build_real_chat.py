"""Mix real human instructions into the chat corpus.

The synthetic turns teach the format and a small handbook; they cannot
teach variety, which is why the model cycled through a fixed set of replies.
Dolly-15k is 15k human-written instruction/response pairs (CC-BY-SA), about a
third grounded in Wikipedia paragraphs, so the model sees thousands of
different questions and answer shapes instead of forty templates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

TURN = "User: {user}\nAssistant: {reply}\n"


def load_dolly(path: str) -> list[tuple[str, str]]:
    """Read instruction/response pairs, capping them to one context window."""
    pairs: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            instruction = row.get("instruction", "").strip()
            context = row.get("context", "").strip()
            response = row.get("response", "").strip()
            if not instruction or not response:
                continue
            user = instruction[:180]
            if context:
                user += "\n" + context[:320]
            pairs.append((user, response[:420]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dolly", default="data/dolly.jsonl")
    parser.add_argument("--chat", default="data/chat_curriculum.txt")
    parser.add_argument("--math", default="data/math.txt")
    parser.add_argument("--out", default="data/chat_real.txt")
    parser.add_argument("--dolly-share", type=float, default=0.4)
    args = parser.parse_args()

    pairs = load_dolly(args.dolly)
    dolly_text = "".join(TURN.format(user=user, reply=reply) for user, reply in pairs)
    chat = Path(args.chat).read_text(encoding="utf-8")
    math_text = Path(args.math).read_text(encoding="utf-8")
    base = chat + math_text[: int(len(chat) * 0.15)]

    share = min(max(args.dolly_share, 0.05), 0.8)
    needed = share * len(base) / (1 - share)
    repeats = max(1, math.ceil(needed / len(dolly_text)))
    text = dolly_text * repeats + base
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"dolly     : {len(pairs):,} human turns, repeated x{repeats}, "
          f"{len(dolly_text) * repeats / len(text):.0%} of the mix")
    print(f"total     : {len(text):,} chars -> {args.out}")


if __name__ == "__main__":
    main()
