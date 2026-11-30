# mini-gpt

A GPT trained from scratch in PyTorch: a byte-level BPE tokenizer learned from
the corpus, a causal self-attention transformer, a cosine learning-rate
schedule, and an autoregressive sampler. No trainer library, no pretrained
weights — a small, readable codebase you can step through end to end.

Trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(15.7 MB of simple children's stories) for 28.6 minutes on an Apple Silicon GPU
via MPS, then fine-tuned twice: first to do arithmetic (87.9% exact match on 280
questions), then to hold a conversation in a `User:` / `Assistant:` format.

The playground is a hybrid assistant. Chat, sums and stories come from the
model; time and date come from the system clock; factual questions are looked
up on Wikipedia and labelled with their source. Conversation, arithmetic and
prose live in the weights, world knowledge does not — that is a tool call, and
[findings §9](docs/findings.md#9-more-data-did-not-mean-more-knowledge) shows
why 15.7M parameters cannot be a knowledge base.

It writes multi-paragraph stories with dialogue and a beginning, middle and end,
because 256 tokens of context is about 190 words — enough for a whole TinyStories
story rather than a fragment of one.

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

The playground now defaults to chat. Same checkpoint, greedy decoding, one turn
from each mode:

```text
» hi
  Hello! Ask me for a story or some arithmetic.

» what is 12 x 7
  12 x 7 = ?  ->  84

» /ask who wrote hamlet
  Hamlet
  Hamlet is a tragedy written by William Shakespeare sometime between 1599 and 1601.
  It is Shakespeare's longest play. Set in Denmark, the play depicts Prince Hamlet
  and his attempts to exact revenge against his uncle, Claudius...
  https://en.wikipedia.org/wiki/Hamlet
  (from Wikipedia: retrieval, not the model's weights)
```

The first two answers are the model; the third is retrieval, labelled as such.
Keeping that distinction visible is the point of the project.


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
| Fine-tunes | 2,500 iterations arithmetic, then 1,700 iterations chat |
| Chat checkpoint | val loss 0.576 on the chat+math mix (step 6,700) |
| Tests | 22 passing |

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
git clone https://github.com/Masood-Umair/mini-gpt.git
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

To teach a finished story model to chat, build the turns and fine-tune it:

```bash
make chat-data     # 140k synthetic User/Assistant turns
python -m mini_gpt.train --data data/chat_curriculum.txt \
    --resume artifacts/checkpoints/model.pt --out-dir artifacts/chat \
    --max-iters 1200 --warmup-iters 80 --lr 1.6e-4 --min-lr 1.6e-5
python scripts/eval_chat.py --checkpoint artifacts/chat/checkpoints/final.pt
```

## Play with it

`./play.sh` opens an interactive chat prompt that streams each reply one token
at a time, so you can feel the model think:

```bash
./play.sh                        # best checkpoint, defaults to 0.85 temperature
./play.sh --temperature 0.6      # safer, more repetitive
./play.sh --tokens 400           # longer continuations (about 1,600 characters)
```

| Command | Effect |
|---|---|
| `hi` (plain text) | chat with the model; history carries across turns |
| `what time is it` | answered from the system clock, not the model |
| `who wrote hamlet` | routed to Wikipedia automatically, source printed |
| `/temp 0.9` | temperature: lower is safer, higher is wilder |
| `/topk 40` | keep only the 40 most likely next tokens (`0` disables) |
| `/topp 0.9` | nucleus sampling, an alternative to top-k |
| `/tokens 300` | tokens per prompt |
| `/seed 42` | reproducible output |
| `/ppl <text>` | perplexity of any text — how surprised the model is |
| `/calc 47 + 58` | ask the model to do the arithmetic itself |
| `47 + 58` (plain text) | recognised as a sum and answered, no command needed |
| `/ask <question>` | answer a factual question from Wikipedia, with its source |
| `/story <prompt>` | continue prose instead of chatting |
| `/speak on` | read replies aloud with the macOS voice |
| `/search <query>` | search the live web: DuckDuckGo answers plus Wikipedia |
| `/wiki <topic>` | print the Wikipedia summary for a topic |
| `/settings`, `/reset`, `/help`, `/quit` | housekeeping |

Ctrl-C during generation stops it without leaving the prompt.

## Chat: a fine-tune, not a hidden prompt

The playground used to continue whatever you typed. It now answers, because
the checkpoint was fine-tuned on 140,000 synthetic turns in a `User:` /
`Assistant:` format: greetings, thanks, small talk, sums asked in words, story
requests, and a ~50-entry factual handbook, with 6% TinyStories replay so the
prose does not rot. Two short runs: 1,200 iterations on the chat mix, then 500
with 18% arithmetic mixed back in after subtraction regressed.

- Turn history is real: the last four turns (up to 200 tokens) go into the
  prompt, so "thanks" after a sum lands in the right place.
- Generation stops as soon as the model starts the next `User:` line.
- `/story <prompt>` keeps the old raw-continuation behaviour, and `/speak on`
  reads replies aloud with the macOS voice — the model writes text, the
  operating system speaks it.
- Free text is routed to the cheapest honest answerer. Time and date come from
  the system clock; `who / what / when / where / why / explain / define`
  questions go to Wikipedia with their source; identity and capability
  questions get short fixed answers; essay and code requests get a refusal.
  Everything else — greetings, thanks, sums, story requests — goes to the
  model. That is why `what time is it` is right and `what are you` no longer
  answers with the date.

Chat-format arithmetic, greedy, 30 questions each: two-digit addition 30/30,
multiplication 29/30, two-digit subtraction 21/30. The subtraction gap is the
format, not the weights: restating `47 - 44 = 3` is harder than answering `3`,
and the model drops the leading-zero case. Typed sums are therefore routed
through the trained Q/A format, where the same weights score 87.5% on
two-digit subtraction and 100% on two-digit addition and multiplication.

Results below ten remain the standing weakness: `47 - 44` comes back as `13`,
the units digit right and a stray leading digit added. Two targeted repairs
were tried and both traded general subtraction for the narrow case, so the
weak spot is documented rather than patched with a calculator. The data-side
fix is a zero-padded answer format or a digit-by-digit scratchpad; see
[docs/findings.md](docs/findings.md#8-a-chatbot-fine-tune-and-the-format-problem).

**The model is not a knowledge base.** Fine-tuning on Dolly-15k — 15,011
human-written instructions, up to 71% of the mix — lowered validation loss but
did not add usable facts: `who wrote hamlet` still got a project blurb and
`explain photosynthesis` got a sentence about a race between animals. 15.7M
parameters (about 31 MB of weights) are already spent on grammar, format and
arithmetic. `/ask <question>` is the honest complement: the model talks, sums
and tells stories, and a factual question is answered from Wikipedia with its
source and an explicit label. The experiment and the numbers are in
[findings §9](docs/findings.md#9-more-data-did-not-mean-more-knowledge).

Be clear about "anything": this is a 15.7M-parameter model with a small
handbook, not a general assistant. It will answer confidently about the news
and be wrong, which is why `/search` exists and why the handbook lives in
`scripts/build_chat_data.py` instead of pretending to be knowledge.

## Maths, and what "search the web" means

Two very different asks, two different mechanisms.

**Arithmetic can live in the weights.** The story model was fine-tuned on
`data/curriculum.txt`: 200,000 generated problems — addition, subtraction,
multiplication, comparisons, and the same sums phrased as one-sentence word
problems — mixed with a 10% replay of TinyStories so the language does not
collapse. Three short cycles (2,500 iterations, about an hour) on top of the
story checkpoint. Answers are decoded greedily in the format the model was
trained on, so the score is computation rather than sampling luck:

```text
Q: 47 + 58 = ?
A: 105
```

| question | exact match |
|---|---|
| one-digit addition | 40/40 (100%) |
| two-digit addition | 40/40 (100%) |
| three-digit addition | 36/40 (90%) |
| two-digit subtraction | 36/40 (90%) |
| three-digit subtraction | 16/40 (40%) |
| multiplication, 2-12 x 2-12 | 40/40 (100%) |
| which number is greater | 38/40 (95%) |
| **all 280 questions** | **246/280 (87.9%)** |

The numbers above are the arithmetic-only checkpoint, which is what the table
was measured on. The shipped checkpoint is the chat fine-tune, and it scores
85.4% on the same benchmark (87.5% on two-digit subtraction, 100% on two-digit
addition and multiplication): learning to chat cost about two points of
arithmetic.

Multiplication is a lookup table a small model can afford; addition and
subtraction need carries, and that is where it still breaks: `779 + 882`
becomes 1651, `59 - 50` becomes 19. A single forward pass keeps the whole
column arithmetic in its residual stream, and the errors cluster on carries.
An explicit scratchpad (write the digit, then write the carry) is the next
thing to train; three-digit subtraction is the weakest bucket.

**Search cannot live in the weights.** Nothing in a 15.7M-parameter
checkpoint trained on children's stories knows what happened yesterday, and
more training cannot supply it: the information was never in the corpus.
`mini_gpt/web.py` makes live HTTP requests instead — DuckDuckGo's Instant
Answer API for entities and definitions, Wikipedia's search and summary APIs
for everything else.

```text
» /search capital of Japan
  1. Capital of Japan  [duckduckgo]
     The capital of Japan is Tokyo. Throughout its history, Japan has had capitals...
» /wiki Grace Hopper
  Grace Brewster Hopper was an American computer scientist, mathematician, and
  United States Navy rear admiral...
```

The model does not write those results — it would hallucinate them. `/calc`
is the model doing arithmetic; `/search` and `/wiki` are the tool doing
retrieval. Keeping the two separate is the honest version of "it can search
the internet": the capability is real, but it comes from the program, not
from the weights.

To reproduce the arithmetic stage:

```bash
python scripts/build_math_data.py            # 200k problems + 10% story replay
python -m mini_gpt.train --data data/curriculum.txt \
    --resume artifacts/checkpoints/model.pt --out-dir artifacts/math \
    --max-iters 2600 --lr 3e-4 --min-lr 3e-5
python scripts/eval_math.py --checkpoint artifacts/math/checkpoints/model.pt
```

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
├── web.py        # search: Wikipedia API, DuckDuckGo instant answers
├── play.py       # interactive terminal playground
├── train.py      # training loop, eval, logging, resume, loss curve
└── sample.py     # generate text from a checkpoint
play.sh                    # launcher for the playground
scripts/analysis.py        # temperature and copying probe
scripts/build_math_data.py # synthetic arithmetic curriculum + replay
scripts/build_chat_data.py # synthetic User/Assistant turns + handbook
scripts/build_real_chat.py # mix real instructions (Dolly-15k) into the corpus
scripts/eval_math.py       # exact-match arithmetic benchmark
scripts/eval_chat.py       # chat-format arithmetic and format check
tests/test_model.py        # shapes, causality, tokenizers, streaming, overfit
tests/test_web.py          # search parsing and failure paths
data/stories.txt           # TinyStories slice (main corpus)
data/math.txt              # 200k synthetic arithmetic examples
data/curriculum.txt        # math plus a 10% replay of the stories
data/chat.txt              # generated chat corpus (make chat-data; gitignored)
data/dolly.jsonl           # Dolly-15k download (make real-chat-data; gitignored)
data/input.txt             # Tiny Shakespeare (the first experiment)
docs/                      # training curve, recorded samples, findings
```

## Tests

```bash
make test   # or: pytest -q
```

22 tests cover the attention shapes and causality, both tokenizers (round-trip,
unseen text, merge state, digit alignment), streaming generation, perplexity
scoring, an overfit sanity check that a tiny model can memorise a tiny corpus,
the playground's arithmetic and free-text routing, chat-history budget, and the
search tool's parsing and failure paths. CI runs them on every push.

## Notes

- 27.9M training tokens is enough for grammar, dialogue and a short arc, not for
  a plot that needs planning beyond one context window.
- Arithmetic works for two-digit addition and multiplication, mostly for
  three-digit addition, and poorly for three-digit subtraction (40%). Carries
  are the failure mode; a scratchpad is the fix, not more data.
- Chat is a format plus a ~50-fact handbook, not knowledge. It is fluent about
  greetings, thanks, sums and stories, and it will invent an answer about
  anything outside the handbook rather than admitting it does not know.
  Fine-tuning on 15k real instructions did not fix that (findings §9): the
  ceiling is capacity, so facts come from `/ask`, not from the weights.
- Typed sums are answered in the arithmetic Q/A format, not the chat format:
  the same weights are 87.5% on two-digit subtraction there against 70% when
  the reply has to restate `47 - 44 = 3`. The format is part of the problem.
- `/speak on` shells out to macOS `say`; on a machine without it the toggle
  still flips but no audio is produced.
- The model has no clock or news, so the playground does not ask it for those:
  a time question reads the system clock, and a factual question is looked up
  on Wikipedia. Left alone the model would return whichever template matches
  most closely (`what time is it` used to produce the "who are you" reply, and
  an essay request produced the capital of Mexico). Long-form requests are
  refused outright rather than faked.
- Search results come from live HTTP requests, so `/search` and `/wiki` need a
  network connection. Offline they print an error and the model keeps working.
- Character-level training is still supported (`--tokenizer char`); it is a
  useful baseline, just an expensive one in tokens per word.
- The machine this ran on is a laptop: MPS throughput varied from 460 to 3,500
  ms/iteration depending on system load, so wall-clock numbers are approximate.
- Fine-tuning while the playground held a Metal context deadlocked once on the
  first `.item()`; training and the playground should not share the GPU.
- Loss curves and samples from the earlier runs are kept under `artifacts/char/`
  and `artifacts/shakespeare/` (both gitignored; the summary lives in
  [docs/findings.md](docs/findings.md)).

## What I would do next

Scale the data before the model: the full TinyStories set is ~2 GB against the
15.7 MB slice used here, and a 30-60M parameter model with the same BPE
vocabulary would use it. A longer context (512-1024 tokens) would let a story
be planned rather than continued.

For arithmetic, train a scratchpad rather than a single jump: let the model
write the digit and the carry at each step, and score the final line. That is
the standard fix for the carry errors above and would probably take
three-digit subtraction from 40% to something respectable.

The knowledge result in §9 sets the real agenda. To put facts in the weights
instead of a tool, the smallest honest step is a 60-100M parameter model
trained on a real corpus (Wikipedia plus web text) for hours to days on this
machine — not another 700-iteration fine-tune. The cheaper step is
retrieval-augmented answering: feed `/ask` results into the prompt and train
the model to quote from them, which needs a model that can copy from context;
easier than reasoning, still not free at 15.7M parameters.

MIT license. TinyStories is by Eldan and Li (2023); the Shakespeare corpus is
Project Gutenberg text.