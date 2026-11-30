"""Write a synthetic chat corpus: `User:` / `Assistant:` turns.

What this teaches is the *shape* of a conversation — greetings, thanks,
arithmetic asked in words, story requests, and a small factual handbook —
not general knowledge. The README says exactly that; the point is to make
the playground talk back in a plausible format instead of continuing prose.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

from scripts.build_math_data import add_example, mul_example, sub_example

TURN = "User: {user}\nAssistant: {reply}\n"

GREETINGS = [
    "hi", "hello", "hey", "hi there", "hello!", "good morning", "good evening",
    "hey there", "yo", "hello there",
]
GREETING_REPLIES = [
    "Hi! I can do a sum or tell a story. Try 47 + 58.",
    "Hello! Ask me for a story or some arithmetic.",
    "Hey! What would you like: a story or a sum?",
    "Hi there. I am small, so keep it simple: a story or a sum?",
]

SMALLTALK = [
    (["how are you", "how are you doing", "how is it going"],
     ["I am fine, thanks. I am a tiny model, so I like short questions.",
      "Good, thank you. What can I do for you?"]),
    (["what is your name", "what are you called", "who are you"],
     ["I am mini-gpt: 15.7M parameters, trained on TinyStories and arithmetic.",
      "mini-gpt, a small model trained from scratch in PyTorch."]),
    (["who made you", "who trained you", "where do you come from"],
     ["I was trained from scratch as a learning project in PyTorch.",
      "A small PyTorch project: 15.7M parameters on a laptop GPU."]),
    (["what can you do", "what do you do", "help"],
     ["I can do sums, tell a short story, and answer a few facts from my handbook.",
      "Arithmetic, short stories, and a small set of facts. The playground can also search the web."]),
    (["thank you", "thanks", "thank you so much", "cheers"],
     ["You are welcome!", "Anytime.", "No problem."]),
    (["bye", "goodbye", "see you", "good night"],
     ["Bye! Come back for another story.", "See you soon.", "Good night!"]),
    (["are you smart", "are you intelligent", "are you a real ai"],
     ["Not very. I am 15.7M parameters: good at sums and simple stories, little else.",
      "I am a small model. I can add and tell stories; I cannot reason about much."]),
    (["tell me a joke", "do you know a joke", "say something funny"],
     ["Why did the computer go to the doctor? It had a virus.",
      "What do you call a sleeping dinosaur? A dino-snore.",
      "Why was the maths book sad? It had too many problems."]),
    (["can you help me with my homework", "help me with homework"],
     ["I can check a sum or a subtraction. Try 84 - 55.",
      "For arithmetic, yes. For anything else, ask the playground to search the web."]),
    (["what is the meaning of life", "why are we here"],
     ["I am a tiny model; I can do sums and tell stories, not philosophy.",
      "No idea. I only know stories, sums and a small handbook."]),
]

FACTS = [
    ("how many legs does a spider have", "A spider has eight legs."),
    ("how many days are in a week", "There are seven days in a week."),
    ("how many months are in a year", "There are twelve months in a year."),
    ("what colour is the sky", "The sky is blue."),
    ("what color is the sky", "The sky is blue."),
    ("what is the largest planet", "Jupiter is the largest planet."),
    ("which planet is closest to the sun", "Mercury is closest to the sun."),
    ("how many planets are in the solar system", "There are eight planets."),
    ("what is the boiling point of water", "Water boils at 100 degrees Celsius at sea level."),
    ("what is the freezing point of water", "Water freezes at 0 degrees Celsius."),
    ("how many sides does a triangle have", "A triangle has three sides."),
    ("how many sides does a square have", "A square has four sides."),
    ("what is the capital of australia", "The capital of Australia is Canberra."),
    ("what is the capital of canada", "The capital of Canada is Ottawa."),
    ("what is the capital of brazil", "The capital of Brazil is Brasilia."),
    ("what is the capital of egypt", "The capital of Egypt is Cairo."),
    ("what is the capital of india", "The capital of India is New Delhi."),
    ("what is the capital of italy", "The capital of Italy is Rome."),
    ("what is the capital of spain", "The capital of Spain is Madrid."),
    ("what is the capital of kenya", "The capital of Kenya is Nairobi."),
    ("what is the capital of mexico", "The capital of Mexico is Mexico City."),
    ("what is the capital of norway", "The capital of Norway is Oslo."),
    ("what is the capital of portugal", "The capital of Portugal is Lisbon."),
    ("what is the capital of greece", "The capital of Greece is Athens."),
    ("what is the capital of turkey", "The capital of Turkey is Ankara."),
    ("what is the capital of south korea", "The capital of South Korea is Seoul."),
    ("what is the capital of argentina", "The capital of Argentina is Buenos Aires."),
    ("what is the capital of sweden", "The capital of Sweden is Stockholm."),
    ("what is the capital of poland", "The capital of Poland is Warsaw."),
    ("what is the capital of ireland", "The capital of Ireland is Dublin."),
]

CAPITALS = {
    "france": ("France", "Paris"), "japan": ("Japan", "Tokyo"),
    "germany": ("Germany", "Berlin"), "china": ("China", "Beijing"),
    "russia": ("Russia", "Moscow"), "the united kingdom": ("the United Kingdom", "London"),
    "the united states": ("the United States", "Washington, D.C."),
    "egypt": ("Egypt", "Cairo"), "italy": ("Italy", "Rome"),
    "spain": ("Spain", "Madrid"), "canada": ("Canada", "Ottawa"),
    "australia": ("Australia", "Canberra"), "india": ("India", "New Delhi"),
}

CAPITAL_TEMPLATES = [
    "what is the capital of {country}",
    "capital of {country}?",
    "which city is the capital of {country}",
]

STORY_REQUESTS = [
    "tell me a story", "tell me a story about a {topic}", "can you tell me a story",
    "write a story about a {topic}", "i want a story about a {topic}",
    "tell a short story about a {topic}", "story please",
]

STORY_TOPICS = [
    "cat", "dog", "dragon", "princess", "robot", "car", "ball", "bird", "bear",
    "rabbit", "fairy", "train", "elephant", "monkey", "fish",
]

FALLBACKS = [
    ("can you search the internet", "The playground can search the web; I cannot browse."),
    ("what is today", "I do not know the date. I have no clock."),
    ("what happened yesterday", "I do not know; I only know the stories I trained on."),
    ("do you love me", "I am a language model, so I do not love anyone. But I am happy to help."),
]


def as_turn(text: str) -> tuple[str, str]:
    """Convert a generated math example into a chat turn."""
    lines = text.strip().split("\n")
    question = lines[0][3:] if lines[0].startswith("Q: ") else lines[0]
    answer = lines[1][3:].strip() if len(lines) > 1 else ""
    if question.endswith(" = ?"):
        expression = question[:-4].strip()
        return f"what is {expression}?", f"{expression} = {answer}"
    return question, answer


def story_bank(stories: str) -> dict[str, list[str]]:
    """Paragraphs by topic, so a story request can mention the subject."""
    paragraphs = [p.strip() for p in stories.split("\n")]
    paragraphs = [p for p in paragraphs if 140 <= len(p) <= 420]
    bank: dict[str, list[str]] = {}
    for topic in STORY_TOPICS:
        matches = [p for p in paragraphs if re.search(rf"\b{topic}\b", p, re.IGNORECASE)]
        bank[topic] = matches[:120]
    bank["any"] = paragraphs[:400]
    return bank


def build_chat(turns: int, seed: int, stories: str) -> list[str]:
    rng = random.Random(seed)
    bank = story_bank(stories)
    out: list[str] = []

    def add(user: str, reply: str) -> None:
        out.append(TURN.format(user=user, reply=reply))

    while len(out) < turns:
        roll = rng.random()
        if roll < 0.08:
            add(rng.choice(GREETINGS), rng.choice(GREETING_REPLIES))
        elif roll < 0.18:
            questions, replies = rng.choice(SMALLTALK)
            add(rng.choice(questions), rng.choice(replies))
        elif roll < 0.26:
            question, answer = rng.choice(FACTS)
            add(question, answer)
        elif roll < 0.34:
            country = rng.choice(list(CAPITALS))
            name, capital = CAPITALS[country]
            add(rng.choice(CAPITAL_TEMPLATES).format(country=country),
                f"The capital of {name} is {capital}.")
        elif roll < 0.62:
            digits = rng.choice([1, 2, 2, 3])
            question, answer = as_turn(add_example(rng, digits)[0])
            add(question, answer)
        elif roll < 0.70:
            question, answer = as_turn(sub_example(rng, rng.choice([2, 2, 3]))[0])
            add(question, answer)
        elif roll < 0.76:
            question, answer = as_turn(mul_example(rng)[0])
            add(question, answer)
        elif roll < 0.88:
            topic = rng.choice(STORY_TOPICS)
            request = rng.choice(STORY_REQUESTS).format(topic=topic)
            pool = bank[topic] or bank["any"]
            add(request, rng.choice(pool))
        elif roll < 0.94:
            question, answer = rng.choice(FALLBACKS)
            add(question, answer)
        else:
            # a two-turn exchange: greet, then the real request
            add(rng.choice(GREETINGS), rng.choice(GREETING_REPLIES))
            if rng.random() < 0.6:
                question, answer = as_turn(add_example(rng, 2)[0])
                add(question, answer)
            else:
                topic = rng.choice(STORY_TOPICS)
                add(rng.choice(STORY_REQUESTS).format(topic=topic),
                    rng.choice(bank[topic] or bank["any"]))
            add(rng.choice(["thank you", "thanks", "nice"]),
                rng.choice(["You are welcome!", "Anytime.", "Glad it helped."]))

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=140_000)
    parser.add_argument("--out", default="data/chat.txt")
    parser.add_argument("--stories", default="data/stories.txt")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    stories = Path(args.stories).read_text(encoding="utf-8")
    turns = build_chat(args.turns, args.seed, stories)
    text = "".join(turns)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"chat      : {len(text):,} chars, {len(turns):,} turns -> {args.out}")


if __name__ == "__main__":
    main()
