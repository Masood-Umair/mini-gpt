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

## Reproduce

```bash
# BPE model (current), ~29 min on MPS
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts

# character-level baseline
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts/char \
    --tokenizer char --max-iters 3400

# the sampling probe used above (point it at either checkpoint)
PYTHONPATH=. python scripts/analysis.py --data data/stories.txt --tokens 160
```