# mini-gpt

A GPT trained from scratch in PyTorch: a byte-level BPE tokenizer learned from
the corpus, a causal self-attention transformer, a cosine learning-rate
schedule, and an autoregressive sampler. No trainer library, no pretrained
weights — a small, readable codebase you can step through end to end.

Trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(15.7 MB of simple children's stories) for 28.6 minutes on an Apple Silicon GPU
via MPS. It writes multi-paragraph stories with dialogue and a beginning,
middle and end, because 256 tokens of context is about 190 words — enough for
a whole TinyStories story rather than a fragment of one.

![training curve](docs/loss_curve.png)

## Sample output

Prompted with `Once upon a time, there was a little girl named Lily`, temperature 0.75,
top-k 40. Unedited:

```text
Once upon a time, there was a little girl named Lily. She loved to play outside and watch the birds. One day, she was playing on the swings when she saw a bird.
Lily wanted to see the bird, so she walked over to it and started to pet it. The bird flew up to her and said, "Hello, little bird! Are you lonely?"
Lily felt happy for the bird and said, "Can I see you?" The bird smiled and said, "Of course, Lily. We can go for some more days to play together."
After they were finished, Lily's mom gave her a hug and said, "Thank you, Lily. You are a good friend."
```

That is five sentences across four paragraphs with consistent characters and
working quotation marks — and still wrong in interesting ways (Lily pets a bird,
then asks it whether it is lonely). More in [docs/samples.md](docs/samples.md);
the measurements are in [docs/findings.md](docs/findings.md).

## Results

| | |
|---|---|
| Parameters | 15.74M |
| Layers / heads / width | 8 / 8 / 384 |
| Context length | 256 tokens (about 190 words) |
| Vocabulary | 4,096 byte-level BPE tokens, trained on the corpus |
| Corpus | 15.7 MB TinyStories, 3.95M tokens, 90/10 train/val split |
| Iterations | 3,400, one cosine cycle |
| Training tokens | 27.9M (about 111M characters) |
| Validation loss | 2.083 (per token) |
| Bits per character | 0.753 |
| Wall clock | 28.6 min on an M-series GPU (MPS) |
| Tests | 14 passing |

Per-token loss is not comparable across tokenizers, so the number that matters
is **bits per character**: 0.753 here, against 0.972 for the earlier
character-level model — a 22% improvement for less wall clock and four times
the usable context.

### What came before

Two earlier versions are kept in the repo. A 4.74M-parameter model on 1.1 MB of
Tiny Shakespeare plateaued at validation loss 1.48 and produced verse-shaped
nonsense; the corpus was the ceiling, not the schedule. The same
character-level architecture then trained on TinyStories at 14.2M parameters,
reaching 0.673 per character over two cosine cycles (5,800 iterations, 54.7
minutes). Fine, but 256 characters is only about 45 words: the model could
write a sentence, not a story. Replacing the tokenizer with BPE — while cutting
training time roughly in half — fixed that. [docs/findings.md](docs/findings.md)
has the comparison.

## Quickstart

```bash
git clone https://github.com/Cretaceous-Dev/mini-gpt.git
cd mini-gpt
make install   # venv + PyTorch
make train     # ~29 min on MPS, longer on CPU
make sample    # generate text from the best checkpoint
make test      # unit tests
```

Or run it by hand:

```bash
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts
python -m mini_gpt.sample --checkpoint artifacts/checkpoints/model.pt \
    --prompt "Once upon a time" --tokens 200 --temperature 0.75 --top-k 40
```

Training writes `artifacts/loss_curve.png`, `artifacts/training_log.csv` and
checkpoints to `artifacts/checkpoints/`. The device is picked automatically
(CUDA → MPS → CPU); pass `--device cpu` to override. Pass `--tokenizer char` to
train the character-level variant instead.

A finished run can be extended instead of restarted. The weights, tokenizer and
model shape come from the checkpoint, while the learning-rate schedule starts
fresh, so a follow-up run gets a new cosine cycle:

```bash
python -m mini_gpt.train --resume artifacts/checkpoints/final.pt \
    --max-iters 800 --lr 2e-4 --warmup-iters 50
```

In practise this helps little once the loss flattens: the character-level run
gained 0.039 from a second cycle, and the gap to better text came from the
tokenizer, not from more steps.

## Play with it

`./play.sh` opens an interactive prompt that streams the continuation one token
at a time, so you can feel the model think:

```bash
./play.sh                        # best checkpoint, defaults to 0.85 temperature
./play.sh --temperature 0.6      # safer, more repetitive
./play.sh --tokens 400           # longer continuations (about 1,600 characters)
```

| Command | Effect |
|---|---|
| `/temp 0.9` | temperature: lower is safer, higher is wilder |
| `/topk 40` | keep only the 40 most likely next tokens (`0` disables) |
| `/topp 0.9` | nucleus sampling, an alternative to top-k |
| `/tokens 300` | tokens per prompt |
| `/seed 42` | reproducible output |
| `/ppl <text>` | perplexity of any text — how surprised the model is |
| `/settings`, `/reset`, `/help`, `/quit` | housekeeping |

Ctrl-C during generation stops it without leaving the prompt.

## How it works

```text
"Once upon a time"  ->  BPE merges  ->  token ids   [3186, 2741, 59, 1487, 8304, ...]
          ->  token + position embeddings
          ->  8 x transformer block
                 x = x + attn(norm(x))     # every token attends to the past only
                 x = x + mlp(norm(x))      # 4x wider feed-forward, GELU
          ->  final norm
          ->  linear head over 4,096 tokens (tied to the embedding)
          ->  next-token probabilities, sampled one at a time
```

- **The tokenizer** is byte-pair encoding implemented from scratch in
  `mini_gpt/bpe.py`: pre-tokenise into words, count adjacent pairs, repeatedly
  merge the most frequent pair, keeping per-word counts so training 4,096 merges
  on 15.7 MB takes a few seconds. The base vocabulary is the 256 byte values, so
  any UTF-8 text can be encoded and decoding is lossless.
- **Causality** comes from the `is_causal=True` flag in PyTorch's fused
  scaled-dot-product attention, so position *t* can only see positions ≤ *t*.
  The causality test perturbs future tokens and asserts earlier logits are
  unchanged.
- **Pre-norm residual blocks** keep gradients well behaved at depth; residual
  output projections are scaled by 1/sqrt(2 * n_layer) at init.
- **Weight tying** between the token embedding and the output head saves
  parameters and usually improves small models.
- **AdamW with decoupled weight decay** applied only to weight matrices, plus
  gradient clipping at 1.0.
- **Warmup + cosine decay** from 6e-4 down to 6e-5 over 3,400 iterations.
- **Sampling** supports temperature, top-k and nucleus (top-p); `generate_stream`
  yields one token at a time so the playground can print as it goes.

## Project layout

```text
mini_gpt/
├── model.py      # attention, MLP, blocks, GPT, sampling
├── tokenizer.py  # character-level tokenizer, JSON save/load
├── bpe.py        # byte-level BPE: trainer, encoder, decoder
├── data.py       # corpus split and random training windows
├── play.py       # interactive terminal playground
├── train.py      # training loop, eval, logging, resume, loss curve
└── sample.py     # generate text from a checkpoint
play.sh              # launcher for the playground
scripts/analysis.py  # temperature and copying probe
tests/test_model.py  # shapes, causality, tokenizers, streaming, overfit check
data/stories.txt     # TinyStories slice (main corpus)
data/input.txt       # Tiny Shakespeare (the first experiment)
docs/                # training curve, recorded samples, findings
```

## Tests

```bash
make test   # or: pytest -q
```

14 tests cover the attention shapes and causality, both tokenizers (round-trip,
unseen text, merge state), streaming generation, perplexity scoring, and an
overfit sanity check that a tiny model can memorise a tiny corpus. CI runs them
on every push.

## Notes

- 27.9M training tokens is enough for grammar, dialogue and a short arc, not for
  a plot that needs planning beyond one context window.
- Character-level training is still supported (`--tokenizer char`); it is a
  useful baseline, just an expensive one in tokens per word.
- The machine this ran on is a laptop: MPS throughput varied from 460 to 3,500
  ms/iteration depending on system load, so wall-clock numbers are approximate.
- Loss curves and samples from the earlier runs are kept under `artifacts/char/`
  and `artifacts/shakespeare/` (both gitignored; the summary lives in
  [docs/findings.md](docs/findings.md)).

## What I would do next

Scale the data before the model: the full TinyStories set is ~2 GB against the
15.7 MB slice used here, and a 30-60M parameter model with the same BPE
vocabulary would use it. A longer context (512-1024 tokens) would let a story
be planned rather than continued.

MIT license. TinyStories is by Eldan and Li (2023); the Shakespeare corpus is
Project Gutenberg text.