# Findings

Notes from training and probing the model, kept honest rather than tidy.

## Setup

| cycle | iterations | tokens | learning rate | wall clock | val loss |
|---|---|---|---|---|---|
| 1 | 3,400 | 27.9M | 6e-4 cosine → 6e-5 | 31.5 min | 0.7124 |
| 2 (resumed) | 2,400 | 19.7M | 3e-4 cosine → 3e-5 | 23.2 min | **0.6734** |
| total | 5,800 | 47.6M | | 54.7 min | |

Both cycles ran on the same 15.7 MB TinyStories corpus with an 8-layer,
384-wide model (14.2M parameters, 256-character context). Cycle 2 loaded the
weights from cycle 1 and restarted the schedule (`--resume`), which is the
standard trick for squeezing a little more out of a converged run.

## 1. The second cycle helped, but less than the first

Validation loss went from 0.7124 to 0.6734, a 5.5% relative improvement;
perplexity went from 2.04 to 1.96. That is real but small: the first cycle
moved loss from 1.47 to 0.71 with less wall clock than cycle 2 spent.

Two details are worth keeping:

- The best checkpoint was at **iteration 5,600**, not at the end. The final
  evaluation (5,800, lr 3e-5) came in at 0.6794, slightly worse. More steps
  are not monotonically better, which is why `train.py` saves the best
  validation checkpoint separately from `final.pt`.
- The curve flattens hard after ~5,000 iterations. This corpus and this model
  size are close to their ceiling; another resume cycle would buy very little.

## 2. Temperature buys variety and sells correctness

`scripts/analysis.py` generates 2 samples per temperature and scores them
against the training text:

| source | invented words | samples copying 32+ chars | longest verbatim run | distinct-2 |
|---|---|---|---|---|
| model, t=0.6 | 0.0% | 100% | 64 chars | 0.87 |
| model, t=0.8 | 0.0% | 100% | 64 chars | 0.93 |
| model, t=1.0 | 2.6% | 100% | 32 chars | 0.96 |
| real held-out stories | 0.0% | 100% | 64 chars | 0.90 |

- Below ~0.85 the model invents almost no new words; at 1.0 it starts
  producing non-words (`ziw`, `terrifie`, `hardelenger`) while its vocabulary
  diversity rises.
- 0.7–0.8 is the useful range: varied phrasing, no invented words.

## 3. Verbatim overlap is the corpus's style, not memorisation

Every model sample shares at least one 32-character run with the training
text — but so does every genuine held-out story, and neither the model nor the
real text reaches 100 characters. TinyStories is deliberately formulaic
("Once upon a time, there was a little girl named …"), so short overlap
measures template reuse, not copying.

The control matters: without the held-out row, the 100% column looks alarming.
Caveat: 2 model samples and 6 held-out excerpts per row, one seed each — this is
an indicator, not a measurement with error bars.

## 4. What still fails

- **Long-range state.** Across a few sentences the model loses track of who is
  speaking and what was established: a father asks his daughter for help and
  then thanks her for it.
- **Semantic drift inside fluent sentences.** "It was a line of planes and long
  dogs landed on it" parses perfectly and means nothing.
- **Context size.** 256 characters is roughly 45 words. A story does not fit
  in one window, so the ending is written without seeing the setup.
- **Token efficiency.** Character-level means 47.6M characters of training
  signal; a BPE tokenizer would see roughly 5–8x more text per step for the
  same compute.

## Reproduce

```bash
# cycle 1
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts

# cycle 2, resuming the weights with a fresh cosine schedule
python -m mini_gpt.train --data data/stories.txt --out-dir artifacts \
    --resume artifacts/checkpoints/final.pt --max-iters 2400 --warmup-iters 100 \
    --lr 3e-4 --min-lr 3e-5 --eval-interval 200

# the sampling probe used above
PYTHONPATH=. python scripts/analysis.py --data data/stories.txt
```