"""Train a mini GPT from scratch.

Example:
    python -m mini_gpt.train --data data/input.txt --out-dir artifacts

The loop is deliberately explicit: sample a batch, forward, backward, clip,
step, evaluate, log, and sample. No trainer framework in between.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from mini_gpt.bpe import BPETokenizer, tokenizer_from_state
from mini_gpt.data import load_corpus
from mini_gpt.model import GPT, GPTConfig
from mini_gpt.tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=str, default="data/stories.txt")
    p.add_argument("--out-dir", type=str, default="artifacts")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    # model
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--tokenizer", type=str, default="bpe", choices=["char", "bpe"],
                   help="character-level or byte-pair encoding (bpe sees ~4x more text per token)")
    p.add_argument("--vocab-size", type=int, default=4096, help="bpe vocabulary size (bpe only)")
    p.add_argument("--digit-split", action="store_true",
                   help="tokenize digits individually; worth it when training BPE on numeric text")
    p.add_argument("--dropout", type=float, default=0.05)
    # optimisation
    p.add_argument("--batch-size", type=int, default=32)
    # NOTE: gradient accumulation (values > 1) can deadlock on the MPS backend in
    # some PyTorch builds, so the default config accumulates in a single pass.
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-iters", type=int, default=3400)
    p.add_argument("--warmup-iters", type=int, default=200)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=0.0, help="stop early after N seconds (0 = off)")
    # bookkeeping
    p.add_argument("--eval-interval", type=int, default=400)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--sample-tokens", type=int, default=400)
    p.add_argument("--sample-prompt", type=str, default="Once upon a time",
                   help="prompt for the periodic sample (default: picked from the vocabulary)")
    p.add_argument("--resume", type=str, default=None,
                   help="checkpoint to continue from; model shape and vocabulary come from it")
    p.add_argument("--log-interval", type=int, default=250)
    return p.parse_args()


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if step < args.warmup_iters:
        return args.lr * (step + 1) / max(1, args.warmup_iters)
    if step >= args.max_iters:
        return args.min_lr
    ratio = (step - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


@torch.no_grad()
def estimate_loss(model: GPT, datasets: dict, eval_iters: int, device: str) -> dict:
    model.eval()
    out = {}
    for split, dataset in datasets.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dataset.random_batch(32, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def plot_curve(history: list[dict], path: Path) -> None:
    """Write the training curve as a PNG (skipped if matplotlib is absent)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not history:
        return
    iters = [h["iter"] for h in history]
    train = [h["train_loss"] for h in history if h["train_loss"] is not None]
    train_iters = [h["iter"] for h in history if h["train_loss"] is not None]
    val = [h["val_loss"] for h in history if h["val_loss"] is not None]
    val_iters = [h["iter"] for h in history if h["val_loss"] is not None]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    if train_iters:
        ax.plot(train_iters, train, color="#5b8cff", lw=1.2, alpha=0.75, label="train")
    if val_iters:
        ax.plot(val_iters, val, color="#ff7a59", lw=2.0, marker="o", ms=3, label="validation")
        best = min(val)
        ax.axhline(best, color="#ff7a59", ls=":", lw=1, alpha=0.6)
        ax.annotate(f"best {best:.3f}", xy=(val_iters[-1], best),
                    xytext=(-8, 8), textcoords="offset points", ha="right",
                    color="#ff7a59", fontsize=9)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("mini-gpt training curve")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def read_history(path: Path) -> list[dict]:
    """Reload the curve written by an earlier run, so a resumed run extends it."""
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append({
                    "iter": int(row["iter"]),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "lr": float(row["lr"]),
                    "elapsed_s": float(row["elapsed_s"]),
                    "tokens_per_s": float(row["tokens_per_s"]),
                })
            except (KeyError, ValueError):
                continue
    return rows


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    out_dir = Path(args.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    resume = torch.load(args.resume, map_location="cpu") if args.resume else None
    tokenizer = None
    if resume is not None:
        state = resume.get("tokenizer") or {"type": "char", "chars": resume["chars"]}
        tokenizer = tokenizer_from_state(state)
        if args.digit_split and isinstance(tokenizer, BPETokenizer):
            tokenizer.set_digit_split(True)
    elif args.tokenizer == "bpe":
        tokenizer = BPETokenizer.train(
            Path(args.data).read_text(encoding="utf-8"), args.vocab_size
        )
        if args.digit_split:
            tokenizer.set_digit_split(True)

    train_ds, val_ds, tokenizer = load_corpus(
        args.data, args.block_size, seed=args.seed, tokenizer=tokenizer
    )

    if resume is not None:
        config = GPTConfig(**resume["config"])
        if config.vocab_size != tokenizer.vocab_size:
            raise SystemExit(
                f"{args.resume} expects vocab {config.vocab_size}, "
                f"its tokenizer has {tokenizer.vocab_size}"
            )
        if config.block_size != args.block_size:
            print(f"note: using the checkpoint's block_size={config.block_size}")
        if (config.n_layer, config.n_head, config.n_embd) != (args.n_layer, args.n_head, args.n_embd):
            print("note: model shape comes from the checkpoint, --n-layer/--n-head/--n-embd ignored")
    else:
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )

    model = GPT(config).to(device)
    if resume is not None:
        model.load_state_dict(resume["model"])
    model.train()
    optimizer = model.configure_optimizers(
        args.weight_decay, args.lr, (args.beta1, args.beta2), device
    )
    start_iter = int(resume.get("iter", 0)) if resume is not None else 0
    best_val = float(resume.get("val_loss", float("inf"))) if resume is not None else float("inf")

    n_params = model.num_parameters(exclude_positions=True)
    tokens_per_iter = args.batch_size * args.grad_accum * args.block_size
    total_tokens = tokens_per_iter * args.max_iters

    print(f"device       : {device}")
    print(f"vocab size   : {tokenizer.vocab_size} ({type(tokenizer).__name__})")
    print(f"corpus       : {len(train_ds) + len(val_ds):,} tokens ({args.data})")
    print(f"model        : {n_params / 1e6:.2f}M parameters, block_size={config.block_size}")
    print(f"schedule     : {args.max_iters} iters, {total_tokens / 1e6:.1f}M tokens, lr {args.lr}")
    if resume is not None:
        print(f"resume       : {args.resume} at iter {start_iter}, val {best_val:.4f}")
    print("-" * 72)

    log_path = out_dir / "training_log.csv"
    appended = resume is not None and log_path.exists()
    history: list[dict] = read_history(log_path) if appended else []
    log_file = log_path.open("a" if appended else "w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    if not appended:
        writer.writerow(["iter", "train_loss", "val_loss", "lr", "elapsed_s", "tokens_per_s"])

    sample_prompt = args.sample_prompt
    if sample_prompt is None:
        for candidate in ("Once upon a time", "ROMEO:"):
            try:
                tokenizer.encode(candidate)
                sample_prompt = candidate
                break
            except Exception:
                continue
        else:
            sample_prompt = "Once upon a time"
    started = time.time()
    running: list[float] = []
    step_times: list[float] = []
    tokens_seen = 0
    stop_reason = "max_iters"

    for step in range(args.max_iters):
        global_iter = start_iter + step + 1
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = train_ds.random_batch(args.batch_size, device)
            _, loss = model(x, y)
            (loss / args.grad_accum).backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        # .item() forces the GPU to finish, so the timing below is honest.
        loss_value = loss.item()
        step_times.append(time.time() - t0)
        tokens_seen += tokens_per_iter
        running.append(loss_value)

        if global_iter % args.log_interval == 0 or step == 0:
            recent = running[-args.log_interval:]
            mean_loss = sum(recent) / len(recent)
            elapsed = time.time() - started
            tok_s = tokens_seen / max(elapsed, 1e-9)
            ms_per_step = 1000 * (sum(step_times[-args.log_interval:]) / len(step_times[-args.log_interval:]))
            ppl = math.exp(min(mean_loss, 20))
            print(
                f"iter {global_iter:5d}/{start_iter + args.max_iters} | loss {mean_loss:.4f} | "
                f"ppl {ppl:6.1f} | lr {lr:.2e} | {ms_per_step:5.1f} ms/it | "
                f"{tok_s / 1000:6.1f}k tok/s | {elapsed / 60:4.1f} min"
            )

        is_last = step + 1 == args.max_iters
        if global_iter % args.eval_interval == 0 or is_last:
            losses = estimate_loss(model, {"train": train_ds, "val": val_ds}, args.eval_iters, device)
            elapsed = time.time() - started
            history.append({
                "iter": global_iter,
                "train_loss": losses["train"],
                "val_loss": losses["val"],
                "lr": lr,
                "elapsed_s": elapsed,
                "tokens_per_s": tokens_seen / max(elapsed, 1e-9),
            })
            writer.writerow([global_iter, round(losses["train"], 5), round(losses["val"], 5),
                             f"{lr:.6g}", round(elapsed, 2), int(tokens_seen / max(elapsed, 1e-9))])
            log_file.flush()
            print(f"  eval @ {global_iter:5d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | ppl {math.exp(losses['val']):.1f}")
            plot_curve(history, out_dir / "loss_curve.png")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {"model": model.state_dict(), "config": vars(config),
                     "tokenizer": tokenizer.state(), "iter": global_iter, "val_loss": best_val},
                    out_dir / "checkpoints" / "model.pt",
                )
            model.eval()
            idx = torch.tensor([tokenizer.encode(sample_prompt)], dtype=torch.long, device=device)
            sample = model.generate(idx, args.sample_tokens, temperature=0.8, top_k=40)
            text = tokenizer.decode(sample[0].tolist())
            print("  sample: " + text[:140].replace("\n", " "))
            model.train()
            if args.max_seconds > 0 and elapsed >= args.max_seconds and not is_last:
                stop_reason = f"time budget ({args.max_seconds:.0f}s)"
                print(f"  stopping early: {stop_reason}")
                break

    elapsed = time.time() - started
    log_file.close()
    torch.save(
        {"model": model.state_dict(), "config": vars(config),
         "tokenizer": tokenizer.state(), "iter": start_iter + step + 1, "val_loss": best_val},
        out_dir / "checkpoints" / "final.pt",
    )
    plot_curve(history, out_dir / "loss_curve.png")
    print("-" * 72)
    print(f"done in {elapsed / 60:.1f} min | best val loss {best_val:.4f} | "
          f"perplexity {math.exp(best_val):.1f} | stopped by {stop_reason}")
    print(f"checkpoints -> {out_dir / 'checkpoints'} | curve -> {out_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    main()