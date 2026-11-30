# Findings

Notes from training and probing the model, kept honest rather than tidy.

## Setup: two tokenizers, same architecture

| | character-level | byte-level BPE |
|---|---|---|
| parameters | 14.20M | 15.74M |
| vocabulary | 95 characters | 4,096 tokens |
| context | 256 characters (~45 words) | 256 tokens (~190 words) |
| iterations | 5,800 (two cosine cycles) | 3,400 (one cycle) |
| tokens trained | 47.6M characters | 27.9M tokens (~111M characters) |
| validation loss | 0.673 per character | 2.083 per token |
| **bits per character** | **0.972** | **0.753** |
| wall clock | 54.7 min | 28.6 min |

Loss per token depends on the tokenizer, so comparisons use **bits per
character**: `loss / ln(2) / chars_per_token`. For the character model that is
just `loss / ln(2)`; for BPE, `2.0834 / 0.6931 / 3.99 = 0.753`.

## 1. The tokenizer was the bottleneck, not the step count

Replacing the character tokenizer with 4,096 BPE merges cut bits per character
by 22% (0.972 → 0.753) while using half the wall clock, and multiplied the
usable context by four: 256 characters is 45 words, 256 tokens is about 190.

Same prompt, same temperature, both models:

```text
char-level (val 0.673):
  Once upon a time, there was a little girl named Lily. She loved to play outside
  in the sunshine. One day, she accidentally saw a big tree. It was a line of
  planes and long dogs landed on it. Lily's mom took her to the tree to buy some
  ice cream.

BPE (val 2.083):
  Once upon a time, there was a little girl named Lily. She loved to play outside
  and watch the birds. One day, she was playing on the swings when she saw a bird.
  Lily wanted to see the bird, so she walked over to it and started to pet it.
  The bird flew up to her and said, "Hello, little bird! Are you lonely?"
```

The character model had already learned English grammar; it simply could not
hold a scene together, because 45 words is a scene and a half. The BPE model
keeps a character, a setting and a conversation across 130 words.

Why the tokenizer matters at fixed compute: a character-level model spends one
token per letter, so every gradient step covers 256 characters and a story does
not fit in the window. BPE packs about 4 characters into a token, so the same
256-token window holds a whole story and each step sees four times more text.
The trainer is not smarter; it is looking at more.

Implementation note: the BPE trainer is ~160 lines of Python with no tokenizer
library. It uses the classic word-frequency algorithm (count pairs across
distinct words, merge, update only affected words) and trains 4,096 merges on
15.7 MB in roughly ten seconds. The base vocabulary is the 256 byte values, so
it never fails on unseen text and decoding is lossless.

## 2. Extra cosine cycles on the character model bought little

Validation loss went from 0.7124 to 0.6734 over a second 2,400-iteration cycle,
a 5.5% relative gain. The first cycle moved loss from 1.47 to 0.71 with less
wall clock than the second one spent.

- The best checkpoint was at iteration 5,600, not at the end: the final
  evaluation (5,800, lr 3e-5) came in at 0.6794. More steps are not
  monotonically better, which is why `train.py` keeps the best validation
  checkpoint separately from `final.pt`.
- The curve flattened after ~5,000 iterations. That is the ceiling of this
  corpus at this context length, not of the schedule.

## 3. Temperature: same trade-off, fewer misspellings

`scripts/analysis.py` generates two samples per temperature and scores them
against the training text. Same probe for both models:

| source | invented words | samples copying 32+ chars | longest verbatim run | distinct-2 |
|---|---|---|---|---|
| char, t=0.6 | 0.0% | 100% | 64 chars | 0.87 |
| char, t=0.8 | 0.4% | 100% | 100 chars | 0.92 |
| char, t=1.0 | 2.5% | 100% | 32 chars | 0.97 |
| BPE, t=0.6 | 0.0% | 100% | 100 chars | 0.90 |
| BPE, t=0.8 | 0.0% | 100% | 64 chars | 0.87 |
| BPE, t=1.0 | 0.8% | 100% | 32 chars | 0.92 |
| real held-out stories | 0.3% | 100% | 100 chars | 0.87 |

- Below ~0.85 neither model invents words. At 1.0 the character model invents
  2.5% non-words (`ziw`, `terrifie`, `hardelenger`) against 0.8% for BPE: the
  subword vocabulary gives it a better prior on spelling.
- 0.7-0.8 is the useful range for both: varied phrasing, no invented words.

## 4. Verbatim overlap is the corpus's style, not memorisation

Every sample shares at least one 32-character run with the training text, but
so does every genuine held-out story, and neither the models nor the real text
exceed 100 characters. TinyStories is deliberately formulaic
("Once upon a time, there was a little girl named ..."), so short overlap
measures template reuse, not copying.

Caveat: two samples per cell and one seed each. The 100-vs-64 ordering flips
between the t=0.6 and t=0.8 rows for both models, which is noise; treat the
table as an indicator, not a measurement with error bars.

## 5. What still fails

- **Speaker and referent drift.** Over 200 tokens the model swaps who is
  talking: in the Ben story, Lily answers for Ben, and a mother is addressed as
  "my loves" by her own children.
- **Repetition at the seams.** He went to the gate the gate; a car, a car, and
  a car. Small models repeat when the context is locally ambiguous.
- **Moral endings collapse.** TinyStories usually ends with a lesson; the model
  produces the shape without the content: she realized that even though she
  could not, she could still watch it, she could still feel happy and proud.
- **Planning horizon.** 190 words is one story. Anything that needs a setup from
  earlier in a longer text is lost.

## 6. Arithmetic: a small model can add, until the carry

The story checkpoint was fine-tuned on 200,000 generated questions — plain
sums and one-sentence word problems over the same operations — with a 10%
replay of TinyStories in the mix so the language would not collapse. Three
short cycles, 2,500 iterations in total (about an hour of MPS time), each
resuming from the previous checkpoint with a fresh cosine schedule:

| cycle | data mix | overall exact match |
|---|---|---|
| 1 | balanced arithmetic | 55.7% (70 questions) |
| 2 | balanced, longer schedule | 67.9% (280 questions) |
| 3 | 45% subtraction, 70%+ addition | **87.9%** (280 questions) |

Per-bucket score of the final model, greedy decoding, 40 fresh questions per
bucket (`scripts/eval_math.py --per-bucket 40 --seed 1066`):

| bucket | exact match |
|---|---|
| one-digit addition | 40/40 |
| two-digit addition | 40/40 |
| three-digit addition | 36/40 |
| two-digit subtraction | 36/40 |
| three-digit subtraction | 16/40 |
| multiplication, 2-12 x 2-12 | 40/40 |
| which is greater | 38/40 |

Three things are worth separating.

**The easy buckets are memorisation, and that is fine.** Multiplication of
two small numbers is a finite table; 15.7M parameters can hold it and the
model never misses. Comparisons are the same kind of lookup.

**The hard buckets are algorithmic, and the errors are carries.** Two-digit
addition was mostly broken in the first probe (its errors were consistently
off by ten) and reached 100% once the data was re-weighted toward the
operations that were failing. Three-digit addition reached 90%; when it
misses, it misses by ten or a hundred: `779 + 882` gives 1651 instead of
1661, `308 + 194` gives 402 instead of 502. Subtraction is worse because a
borrow changes the next column: `59 - 50` gives 19, `76 - 76` gives 10.
These are not tokenizer artifacts — the BPE vocabulary contains no
multi-digit tokens at all, so every digit is already its own token, and the
model still has to carry the whole column arithmetic in one forward pass.

**Validation loss across cycles is not comparable.** Each cycle trained on a
different mix, so the numbers moved (0.683 -> 0.736) while accuracy rose. The
checkpoint tracker keeps the best loss, which is why the repair cycle saved
only `final.pt`: its loss never beat the checkpoint it started from. The
lesson is to track the metric you care about, not the proxy.

What the numbers do not support is a claim that the model "understands"
arithmetic. It has learned the column algorithm well enough to execute it
most of the time on two digits, and it degrades exactly where the algorithm
needs an intermediate state.

## 7. Search is a tool, not a weight

"Can it search the internet" has two possible meanings, and they land on
opposite sides of the parameter boundary.

A 15.7M-parameter model trained on children's stories cannot know the news.
The information is not in the corpus, so no amount of further training on
that corpus produces it; the model would answer from priors and invent the
rest. Retrieval is therefore a program, not a training objective:
`mini_gpt/web.py` issues live HTTP requests and prints what came back.
DuckDuckGo's Instant Answer API covers entities and definitions; Wikipedia's
MediaWiki search and REST summary endpoints cover the rest. Results are
annotated with their source so nothing looks model-generated.

The alternative — scraping DuckDuckGo's HTML — does not work from a script
any more: the endpoint returns a 15 KB anomaly/challenge page with zero
parseable results, and Mojeek answers 403. The instant-answer and MediaWiki
APIs are keyless and return JSON, which is why the tool uses them.

Two consequences are visible in the playground. First, offline the command
fails cleanly (`search unavailable: network error: offline`) instead of
inventing a result; the model itself keeps working. Second, keyword search is
not a question answerer: `who invented the compiler` returns Wikipedia's
"History of compiler construction" and a page about crossword designers
before anything about Grace Hopper, while `capital of Japan` is answered
directly by the instant-answer API. Retrieval quality is the search engine's,
not the model's.

The boundary is the interesting engineering: `/calc` is the network doing
arithmetic, `/search` and `/wiki` are the network doing retrieval, and the
15.7M weights do neither. Calling that "the model can search the web" is only
true if the claim is about the program.
## 8. A chatbot fine-tune, and the format problem

The arithmetic checkpoint could answer a sum but could not answer a greeting:
typed prose was continued as prose, so `hello how are you?` returned arithmetic
Q/A noise. The fix was a supervised fine-tune on 140,000 synthetic turns in a
`User: ...` / `Assistant: ...` format (13.2 MB): greetings, thanks, small talk,
sums phrased in words, story requests, and a ~50-entry handbook of capitals and
facts, with 6% TinyStories replay so the prose did not collapse.

Run 1, 1,200 iterations from the arithmetic checkpoint (val loss 1.42 on chat
text), already produced correct-looking turns:

```
User: hi
Assistant: Hi! I can do a sum or tell a story. Try 47 + 58.
User: tell me a joke
Assistant: Why did the computer go to the doctor? It had a virus.
```

Run 2 added 18% arithmetic back for 500 iterations, because two-digit
subtraction had slipped from 90% to 73%. It recovered to 87.5% on the
arithmetic benchmark (85.4% overall, against 87.9% before chatting).

Chat-format arithmetic on the shipped checkpoint, greedy, 30 questions per
bucket: two-digit addition 30/30, multiplication 29/30, two-digit subtraction
21/30. The subtraction gap is a *format* effect: in the chat the model restates
`47 - 44 = 3`, and restating the operands is harder than emitting the answer.
Routing typed sums through the trained Q/A format recovers the same weights to
87.5% on two-digit subtraction and 100% on addition and multiplication.

A second failure is more interesting. Results below ten are a blind spot:
`47 - 44` is answered `13`, `40 - 31` is `19`. The model computes the units
digit correctly and then keeps a stray leading digit, as if the empty tens
column had to be filled. Two repairs were tried:

- 300 iterations on 60,000 small-result questions: small results went 8/20 to
  20/20, but general two-digit subtraction collapsed from 80% to 15%. The
  model had learned "subtract until the answer is small", not subtraction.
- 120 iterations on a balanced mix (small results, borrow cases, general sums):
  no gain at all, 9/20.

So the shipped model keeps the general skill and documents the blind spot
rather than trading one for the other. A zero-padded answer format (`03`
instead of `3`) or a digit-by-digit scratchpad is the principled fix; both mean
retraining the arithmetic stage, not patching the chat stage.

The honest summary: this is a 15.7M model that has learned the *shape* of a
conversation and a small handbook, and it answers fluently enough to hide that
boundary. It will not admit ignorance and it will invent facts. `/search` stays
the escape hatch, and it is a tool call, not knowledge in the weights.

## 9. More data did not mean more knowledge

The complaint that the chatbot "only has a set number of responses" is
correct, and it is a property of the synthetic corpus. The obvious fix is
real instruction data, so the model was fine-tuned on Dolly-15k: 15,011
human-written instruction/response pairs, about a third grounded in Wikipedia
paragraphs.

Two mixes were tried, both starting from the chat checkpoint:

| mix | Dolly share | val loss | probe result |
|---|---|---|---|
| chat + math + Dolly | 43% | 0.80 | canned replies dominate |
| Dolly-heavy | 71% | 0.60 | still canned, some answers nonsensical |

Lower validation loss just means the model fits the text better. The probes
did not improve: `who wrote hamlet` produced a project blurb, `explain
photosynthesis` produced a sentence about a race between two animals, and
`what is the tallest mountain` came back unrelated. The one fact it got right,
`the capital of Australia is Canberra`, is also in the synthetic handbook, so it
is not evidence that Dolly taught it anything.

The reason is capacity, not data volume. The checkpoint has 15.7M parameters —
about 31 MB at half precision — and they are already spent on grammar, the
conversation format, arithmetic and story structure. Storing world facts needs
both parameters and tokens at a different order of magnitude: GPT-2 small is
124M parameters trained on ~40 GB of web text, and even that hallucinates
confidently. A 15.7M model trained on ~28M tokens cannot be a knowledge base,
and a fine-tune on 15k examples does not change that.

What actually works at this scale is composition, and that is what `/ask`
does: the model handles conversation, arithmetic and stories; a factual
question goes to Wikipedia, and the playground prints the article summary with
its URL and a line saying it came from retrieval rather than the weights.

The honest next step for real knowledge is not another fine-tune. It is a
larger model on a real corpus for hours to days, or retrieval-augmented
answering with a model big enough to read the retrieved text — both are
different projects, not a longer training run.

## Reproduce

```bash
# BPE model (current), ~29 min on MPS
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts

# character-level baseline
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts/char \
    --tokenizer char --max-iters 3400

# the sampling probe used above (point it at either checkpoint)
PYTHONPATH=. python scripts/analysis.py --data data/stories.txt --tokens 160

# arithmetic fine-tune + exact-match benchmark
python scripts/build_math_data.py
python -m mini_gpt.train --data data/curriculum.txt \
    --resume artifacts/checkpoints/model.pt --out-dir artifacts/math \
    --max-iters 2600 --lr 3e-4 --min-lr 3e-5
python scripts/eval_math.py --checkpoint artifacts/math/checkpoints/model.pt \
    --per-bucket 40

# chat fine-tune from the arithmetic checkpoint, then the mixed repair
PYTHONPATH=. python scripts/build_chat_data.py --out data/chat.txt
python -m mini_gpt.train --data data/chat_curriculum.txt \
    --resume artifacts/checkpoints/model.pt --out-dir artifacts/chat \
    --max-iters 1200 --warmup-iters 80 --lr 1.6e-4 --min-lr 1.6e-5
python scripts/eval_chat.py --checkpoint artifacts/chat/checkpoints/final.pt

# the knowledge experiment: mix in real instructions (Dolly-15k)
curl -sL -o data/dolly.jsonl \
    https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl
PYTHONPATH=. python scripts/build_real_chat.py --dolly-share 0.71
python -m mini_gpt.train --data data/chat_real.txt \
    --resume artifacts/checkpoints/model.pt --out-dir artifacts/real \
    --max-iters 700 --lr 1.2e-4 --min-lr 1.2e-5
```