"""Score the chat model: conversational arithmetic and format compliance."""

from __future__ import annotations

import argparse
import random

import torch

from mini_gpt.model import GPT
from scripts.build_math_data import add_example, mul_example, sub_example

GREETINGS = ["hi", "hello", "how are you", "who are you", "thanks", "tell me a joke"]


def complete(model, tokenizer, prompt: str, device: str, tokens: int = 48) -> str:
    """Greedy reply, stopped where the next User turn would start."""
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    text = ""
    with torch.no_grad():
        for token in model.generate_stream(idx, tokens, temperature=1.0, top_k=1):
            text += tokenizer.decode([int(token.item())])
            if "\nUser:" in text:
                text = text.split("\nUser:", 1)[0]
                break
    return text.strip()


def normalise(text: str) -> str:
    return text.strip().rstrip(".").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/chat/checkpoints/model.pt")
    parser.add_argument("--questions", type=int, default=30)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model, tokenizer, _ = GPT.from_checkpoint(args.checkpoint, device=device)
    model.eval()
    rng = random.Random(args.seed)

    builders = [
        ("add2", lambda rng: add_example(rng, 2)[0]),
        ("sub2", lambda rng: sub_example(rng, 2)[0]),
        ("mul", lambda rng: mul_example(rng)[0]),
    ]
    print(f"checkpoint : {args.checkpoint}")
    total = correct = 0
    failures: list[str] = []
    for label, build in builders:
        hits = 0
        for _ in range(args.questions):
            question, answer = build(rng).strip().split("\n")
            question = question[3:].strip()
            answer = answer[3:].strip()
            if question.endswith(" = ?"):
                expression = question[:-4].strip()
                expected = f"{expression} = {answer}"
                prompt = f"User: what is {expression}\nAssistant:"
            else:
                expected = answer
                prompt = f"User: {question}\nAssistant:"
            got = complete(model, tokenizer, prompt, device)
            if normalise(got) == normalise(expected):
                hits += 1
            elif len(failures) < 6:
                failures.append(f"[{label}] {question} -> {got!r} (expected {expected!r})")
            total += 1
        correct += hits
        print(f"  {label:6s} {hits:3d}/{args.questions}")

    print(f"  format {correct}/{total} exact")

    print("\ngreeting and small-talk replies (not scored)")
    for greeting in GREETINGS:
        got = complete(model, tokenizer, f"User: {greeting}\nAssistant:", device, tokens=36)
        print(f"  User: {greeting}\n  Assistant: {got}\n")
    if failures:
        print("failures")
        for line in failures:
            print("  " + line)


if __name__ == "__main__":
    main()
