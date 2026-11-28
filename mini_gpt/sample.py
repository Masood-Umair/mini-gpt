"""Generate text from a trained checkpoint.

    python -m mini_gpt.sample --checkpoint artifacts/checkpoints/model.pt \
        --prompt "ROMEO:" --tokens 400 --temperature 0.85 --top-k 40
"""

from __future__ import annotations

import argparse

import torch

from mini_gpt.model import GPT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="artifacts/checkpoints/model.pt")
    p.add_argument("--prompt", default="ROMEO:")
    p.add_argument("--tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--samples", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tokenizer, device = GPT.from_checkpoint(args.checkpoint)
    print(f"loaded {args.checkpoint} ({device}) | "
          f"{model.num_parameters(exclude_positions=True) / 1e6:.2f}M params | "
          f"vocab {tokenizer.vocab_size}")
    if any(ch not in tokenizer.stoi for ch in args.prompt):
        raise SystemExit(f"prompt {args.prompt!r} contains characters outside the vocabulary")
    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    for i in range(args.samples):
        out = model.generate(
            idx, args.tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p,
        )
        print("\n" + "=" * 72)
        print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
