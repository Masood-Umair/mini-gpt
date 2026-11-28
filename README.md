# mini-gpt

A GPT trained from scratch in PyTorch — a character-level tokenizer, a causal
self-attention transformer, a cosine learning-rate schedule, and an
autoregressive sampler. No trainer library, no pretrained weights: about 650
lines of readable Python that you can step through end to end.

Trained on [Tiny Shakespeare](https://github.com/karpathy/char-rnn) (1.1 MB) for
under 12 minutes on an Apple Silicon GPU via MPS.

![training curve](docs/loss_curve.png)

## Sample output

Prompted with `ROMEO:`, temperature 0.8, top-k 40:

```text
ROMEO:
I have thee to the thing's needful seat flag,
Compare their afternoons am the people's last.
Treason, thou dest the dark of your own tears!
But have been an else what's live;
And with thou knew not to know what thou say in;
And I have a still pluck'd and to heavenhed me,
For saw which thy world soul with shortly,
Who round, she either was again.

First Servingman:
What, what?
```

## Results

| | |
|---|---|
| Parameters | 4.74M |
| Layers / heads / width | 6 / 8 / 256 |
| Context length | 192 tokens |
| Vocabulary | 65 characters |
| Training tokens | 21.5M |
| Final validation loss | 1.477 |
| Validation perplexity | 4.4 |
| Wall clock | 11.6 min on an M-series GPU (MPS) |
| Tests | 10 passing |

Perplexity is `exp(loss)` — the model is roughly as uncertain as choosing
between 4 equally likely next characters.

## Quickstart

```bash
git clone https://github.com/Cretaceous-Dev/mini-gpt.git
cd mini-gpt
make install   # venv + PyTorch
make train     # ~12 min on MPS, longer on CPU
make sample    # generate text from the best checkpoint
make test      # unit tests
```

Or run it by hand:

```bash
python -m mini_gpt.train --data data/input.txt --out-dir artifacts
python -m mini_gpt.sample --checkpoint artifacts/checkpoints/model.pt \
    --prompt "ROMEO:" --tokens 400 --temperature 0.8 --top-k 40
```

Training writes `artifacts/loss_curve.png`, `artifacts/training_log.csv` and
checkpoints to `artifacts/checkpoints/`. The device is picked automatically
(CUDA → MPS → CPU); pass `--device cpu` to override.

## Play with it

`./play.sh` opens an interactive prompt that streams the continuation one
character at a time, so you can feel the model think:

```bash
./play.sh                        # best checkpoint, defaults to 0.85 temperature
./play.sh --temperature 0.6      # safer, more repetitive
./play.sh --tokens 400           # longer continuations
```

| Command | Effect |
|---|---|
| `/temp 0.9` | temperature: lower is safer, higher is wilder |
| `/topk 40` | keep only the 40 most likely next characters (`0` disables) |
| `/topp 0.9` | nucleus sampling, an alternative to top-k |
| `/tokens 300` | characters per prompt |
| `/seed 42` | reproducible output |
| `/ppl <text>` | perplexity of any text — how surprised the model is |
| `/settings`, `/reset`, `/help`, `/quit` | housekeeping |

Ctrl-C during generation stops it without leaving the prompt.

## How it works

```text
"ROMEO:"  ->  token ids      [40, 57, 49, 51, 47, 41]
          ->  token + position embeddings
          ->  6 x transformer block
                 x = x + attn(norm(x))     # every token attends to the past only
                 x = x + mlp(norm(x))       # 4x wider feed-forward, GELU
          ->  final norm
          ->  linear head over 65 characters (tied to the embedding)
          ->  next-character probabilities, sampled one at a time
```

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
- **Warmup + cosine decay** from 6e-4 down to 6e-5 over the full run.
- **Sampling** supports temperature, top-k and nucleus (top-p).

## Project layout

```text
mini_gpt/
├── model.py      # attention, MLP, blocks, GPT, sampling
├── tokenizer.py  # character <-> id mapping, JSON save/load
├── data.py       # corpus split and random training windows
├── play.py       # interactive terminal playground
├── train.py      # training loop, eval, logging, loss curve
└── sample.py     # generate text from a checkpoint
play.sh              # launcher for the playground
tests/test_model.py  # shapes, causality, tokenizer, overfit check
data/input.txt       # Tiny Shakespeare
docs/                # training curve + recorded samples
```

## Tests

`python -m pytest` covers tokenizer round-trips, output shapes, causal masking,
context-length checks, generation bounds, and an overfitting sanity check that
a tiny model can memorise 64 tokens of random text.

## Notes and limitations

- Character-level: the vocabulary is 65 characters, so sequences are longer
  than with a BPE tokenizer. Good for learning, not competitive with a real LLM.
- Trained for ~21M tokens on an 11-minute budget; it reproduces Shakespeare's
  *style* but not its meaning, and spelling drifts by design.
- Gradient accumulation can deadlock on MPS with some PyTorch builds, so the
  default configuration runs one forward/backward pass per step.
- CPU works but is roughly an order of magnitude slower; reduce `--max-iters`
  for a quick smoke run.

## What I would do next

A byte-pair tokenizer, rotary position embeddings, `torch.compile`, and a tiny
streaming web demo for prompting the model in the browser.

## License

MIT — see [LICENSE](LICENSE). Tiny Shakespeare text is public domain.