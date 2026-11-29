# mini-gpt

A GPT trained from scratch in PyTorch: a character-level tokenizer, a causal
self-attention transformer, a cosine learning-rate schedule, and an
autoregressive sampler. No trainer library, no pretrained weights — about
1,060 lines of readable Python you can step through end to end.

Trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(15.7 MB of simple children's stories) over two training cycles and 54 minutes
on an Apple Silicon GPU via MPS. It writes grammatical English — sentences, quotation marks, story
openings and endings — because the corpus is repetitive enough for a
14M-parameter model to learn its patterns.

![training curve](docs/loss_curve.png)

## Sample output

Prompted with `One day, Ben found a small box`, temperature 0.7, top-k 40:

```text
One day, Ben found a small box in the room. He was very thirsty and he knew he had to learn new things.
As Ben was walking by, he noticed an old man who was sad. He looked around, but couldn't find him. He remembered that he had to stay with his toy
```

More in [docs/samples.md](docs/samples.md), including what it still gets wrong.
The measurements — loss per cycle, temperature sweep, memorisation control — are
in [docs/findings.md](docs/findings.md).

## Results

| | |
|---|---|
| Parameters | 14.20M |
| Layers / heads / width | 8 / 8 / 384 |
| Context length | 256 characters |
| Vocabulary | 95 characters |
| Corpus | 15.7 MB TinyStories, 90/10 train/val split |
| Iterations | 5,800 across two cosine cycles |
| Training tokens | 47.6M |
| Final validation loss | 0.673 |
| Validation perplexity | 1.96 |
| Wall clock | 54.7 min on an M-series GPU (MPS) |
| Tests | 10 passing |

Perplexity is `exp(loss)`: the model is about as uncertain as choosing between
2 equally likely next characters.

An earlier run used a 4.74M-parameter model on 1.1 MB of Tiny Shakespeare. It
plateaued at validation loss 1.48 after 3,500 iterations and produced
verse-shaped nonsense, because the corpus was the ceiling, not the schedule.
More data, a wider model and a longer run cut that loss roughly in half. A
second resume cycle then took it from 0.712 to 0.673, with sharply diminishing
returns — [docs/findings.md](docs/findings.md) has the curve and the reasoning.

## Quickstart

```bash
git clone https://github.com/Cretaceous-Dev/mini-gpt.git
cd mini-gpt
make install   # venv + PyTorch
make train     # ~31 min on MPS, longer on CPU
make sample    # generate text from the best checkpoint
make test      # unit tests
```

Or run it by hand:

```bash
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts
python -m mini_gpt.sample --checkpoint artifacts/checkpoints/model.pt \
    --prompt "Once upon a time" --tokens 400 --temperature 0.75 --top-k 40
```

Training writes `artifacts/loss_curve.png`, `artifacts/training_log.csv` and
checkpoints to `artifacts/checkpoints/`. The device is picked automatically
(CUDA → MPS → CPU); pass `--device cpu` to override.

A finished run can be extended instead of restarted. The weights, vocabulary
and model shape come from the checkpoint, while the learning-rate schedule
starts fresh, so a follow-up run gets a new cosine cycle:

```bash
python -m mini_gpt.train --resume artifacts/checkpoints/final.pt \
    --max-iters 800 --lr 2e-4 --warmup-iters 50
```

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
"Once upon a time"  ->  token ids   [45, 74, 67, 66, 1, 82, 81, 66, 74, ...]
          ->  token + position embeddings
          ->  8 x transformer block
                 x = x + attn(norm(x))     # every token attends to the past only
                 x = x + mlp(norm(x))      # 4x wider feed-forward, GELU
          ->  final norm
          ->  linear head over 95 characters (tied to the embedding)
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
- **Warmup + cosine decay** from 6e-4 down to 6e-5 over 3,400 iterations.
- **Sampling** supports temperature, top-k and nucleus (top-p).

## Project layout

```text
mini_gpt/
├── model.py      # attention, MLP, blocks, GPT, sampling
├── tokenizer.py  # character <-> id mapping, JSON save/load
├── data.py       # corpus split and random training windows
├── play.py       # interactive terminal playground
├── train.py      # training loop, eval, logging, resume, loss curve
└── sample.py     # generate text from a checkpoint
play.sh              # launcher for the playground
scripts/analysis.py  # temperature and copying probe
tests/test_model.py  # shapes, causality, tokenizer, streaming, overfit check
data/stories.txt     # TinyStories slice (main corpus)
data/input.txt       # Tiny Shakespeare (the first experiment)
docs/                # training curve, recorded samples, findings
```

## Tests

`python -m pytest` covers tokenizer round-trips, output shapes, causal masking,
context-length checks, streaming generation, perplexity scoring, and an
overfitting sanity check that a tiny model can memorise 64 tokens of random text.

## Notes and limitations

- Character-level: the vocabulary is 95 characters, so sequences are longer
  than with a BPE tokenizer. Good for learning, not competitive with a real LLM.
- 47.6M training tokens is enough for grammar and local coherence, not plot.
  Sentences hold up; who is speaking to whom often drifts, and rare words are
  sometimes invented. [docs/samples.md](docs/samples.md) shows the failure
  modes honestly.
- Gradient accumulation can deadlock on MPS with some PyTorch builds, so the
  default configuration runs one forward/backward pass per step.
- CPU works but is roughly an order of magnitude slower; reduce `--max-iters`
  for a quick smoke run.

## What I would do next

A byte-pair tokenizer, rotary position embeddings, `torch.compile`, and a tiny
streaming web demo for prompting the model in the browser.

## License

MIT — see [LICENSE](LICENSE). Tiny Shakespeare is public domain; TinyStories
comes from Eldan & Li, *TinyStories: How Small Can Language Models Be and
Still Speak Coherent English?* (2023).