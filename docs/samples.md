# Recorded samples

Model output, unedited. Sections 1-3 are from the story checkpoint (BPE,
validation loss 2.083, now kept at `artifacts/stories/checkpoints/model.pt`);
section 4 is the arithmetic fine-tune (`artifacts/checkpoints/model.pt`).

## 1. `Tom wanted to help his mom` — temperature 0.7, top-k 40

```text
Tom wanted to help his mom, so he asked his mom if he could help. His mom said yes and they went to the market.
At the market, Tom saw a big gate, but he thought it would be very expensive. He asked his mom if he could help him, but she said no. So Tom went to the gate the gate and found a shiny ball. She was so happy and thanked Tom for helping her.
Tom used the ball to fix the gate. He was so happy to help his mom and they went home together. Tom learned that if you try hard, you might get very own.
```

## 2. `Once upon a time, there was a little girl named Lily` — temperature 0.75, top-k 40

```text
Once upon a time, there was a little girl named Lily. She loved to play outside and watch the birds. One day, she was playing on the swings when she saw a bird.
Lily wanted to see the bird, so she walked over to it and started to pet it. The bird flew up to her and said, "Hello, little bird! Are you lonely?"
Lily felt happy for the bird and said, "Can I see you?" The bird smiled and said, "Of course, Lily. We can go for some more days to play together."
After they were finished, Lily's mom gave her a hug and said, "Thank you, Lily. You are a good friend."
```

## 3. `One day, Ben found a small box` — temperature 0.7, top-k 40

```text
One day, Ben found a small box with a lot of crayons. They wanted to draw a car with it. They used the crayons to draw a car, a car, and a car. They drew pictures of their car, their mom and dad, their dad.
"Look, look at the car!" Ben said. "It is so big and strong!"
"Yes, it is!" Lily said. "It is so big and heavy!"
They smiled and hugged their mom. They put the box on the table and pretended to be a train driver. They had a lot of fun.
But then, they heard a loud noise. It was their mom. She was watching them from the living room. She had heard them from the living room.
"What are you doing?" she asked. "That's my truck, my loves. Do you want to see it up there?"
```

For comparison, the earlier character-level model at validation loss 0.673 on
the same prompt and temperature:

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she accidentally saw a big tree. It was a line of planes and long dogs landed on it. Lily's mom took her to the tree to buy some ice cream.
```

What is wrong with them is as useful as what is right: grammar and quotation
marks hold for paragraphs at a time, speakers drift, and a sentence can be
fluent and meaningless at once. See [findings.md](findings.md) for the numbers.

## 4. Arithmetic and the web — the fine-tuned model

`/calc` asks the model itself (`Q: 779 + 882 = ?`, greedy decode); the search
output is `mini_gpt/web.py` querying DuckDuckGo and Wikipedia, not the model.

```text
» /calc 779 + 882
    779 + 882  ->  1651        # wrong: 1661, a dropped carry
» /calc 59 - 50
    59 - 50  ->  19            # wrong: 9, the borrow case
» /calc 7 x 8
    7 x 8  ->  56
» /search capital of Japan
  1. Capital of Japan  [duckduckgo]
     The capital of Japan is Tokyo. Throughout its history, Japan has had capitals at
     locations other than Tokyo. Heijō-kyō, in present-day Nara, became the imperial
     capital in 710, following earlier capitals in the Asuka and Fujiwara areas.
     https://en.wikipedia.org/wiki/Capital_of_Japan
  2. Capital of Japan  [wikipedia]
     The capital of Japan is Tokyo. ...
```

The arithmetic failures are the interesting part: the two-digit sums are right
almost always and the misses cluster exactly where a carry or a borrow is
needed. See [findings.md](findings.md#6-arithmetic-a-small-model-can-add-until-the-carry).

## 5. Chat — the fine-tuned model, transcripts

The playground now answers instead of continuing. `/story` keeps the old
continuation behaviour for comparison.

```text
» hi
  Hello! Ask me for a story or some arithmetic.

» tell me a story about a cat
  The next day, Lily and the cat went for a walk in the park. They saw a big dog on the
  park. The dog was not funny. It was bark of them and bites its eyes. Lily and Tom were
  scared. They did not know the dog. They ran into the house.

» what is 12 x 7
  12 x 7 = ?  ->  84

» thanks
  Anytime.

» /quit
  bye
```

The story request stayed grammatical but forgot the requested animal after two
sentences: topic control is a 15.7M-parameter limit, not a formatting bug. The
arithmetic reply and the thanks turn are correct, and the thanks turn proves the
history is in the prompt — without it, the model would not know what "thanks"
refers to.

The weak spot is single-digit results, visible when the reply has to restate the
sum:

```text
» what is 47 - 44
  47 - 44 = ?  ->  13
```

The units digit is right and a stray leading `1` appears, as if the empty tens
column had to be filled. Two targeted repairs are documented in
[findings.md](findings.md#8-a-chatbot-fine-tune-and-the-format-problem); both
traded the general skill for the narrow one, so the model keeps the general
skill and the limitation is documented instead.

The playground no longer lets the model answer those, because it cannot. Time,
identity and facts are routed before the model is called:

```text
» what time is it
  It is 22:32 on Sunday 29 November 2026.
  (from the system clock, not the model)

» what are you
  I am mini-gpt: 15.7M parameters, trained from scratch in PyTorch. I chat,
  add and multiply, and tell stories. Facts come from Wikipedia via /ask; I
  have no clock or news of my own.

» whats the meaning of life
  Meaning of life
  The meaning of life is the concept of an individual's life, human life, or
  existence in general having an inherent significance or a philosophical point...
  https://en.wikipedia.org/wiki/Meaning_of_life
  (from Wikipedia: retrieval, not the model's weights)
```

The weights alone would still answer all three wrongly; that is the capacity
limit in [findings.md §9](findings.md#9-more-data-did-not-mean-more-knowledge).
The router decides which component answers instead of asking the model to guess.
The model keeps the turns it is good at: greetings, thanks, sums and stories.


## 6. `/ask` — correct answers that do not come from the weights

The same question, answered by the model and by retrieval:

```text
» who wrote hamlet
  A small PyTorch project: 15.7M parameters on a laptop GPU.

» /ask who wrote hamlet
  looking it up ...
  Hamlet
  Hamlet is a tragedy written by William Shakespeare sometime between 1599 and 1601.
  It is Shakespeare's longest play. Set in Denmark, the play depicts Prince Hamlet
  and his attempts to exact revenge against his uncle, Claudius, who has murdered
  Hamlet's father in order to seize his throne and marry Hamlet's mother.
  https://en.wikipedia.org/wiki/Hamlet
  (from Wikipedia: retrieval, not the model's weights)
```

That contrast is the whole finding of §9: the weights answer with a memorised
sentence, retrieval answers the question. The label is not decoration — without
it, a reader would credit the model for a fact it never stored.

