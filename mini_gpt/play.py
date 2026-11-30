"""Interactive terminal playground for a trained mini-gpt checkpoint.

Run it from the repo root:

    ./play.sh
    ./play.sh --checkpoint artifacts/checkpoints/final.pt --temperature 0.7

Type any text and press enter. Free text is routed: time and date come from
the system clock, factual questions go to Wikipedia, sums go to the arithmetic
model, and everything else goes to the chat model. Commands start with a
slash; see /help.
"""

from __future__ import annotations

import argparse
import datetime
import math
import re
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from mini_gpt import web
from mini_gpt.model import GPT

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
RED = "\033[31m"


class Style:
    """Tiny ANSI helper that becomes a no-op when colour is disabled."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def __call__(self, text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if self.enabled else text


@dataclass
class Settings:
    temperature: float = 0.85
    top_k: int = 40
    top_p: float | None = None
    tokens: int = 220
    seed: int | None = None
    speak: bool = False


HELP = "\n".join([
    "commands",
    "  /help              show this help",
    "  /speak on|off      read the model's replies aloud (macOS voice)",
    "  /story <prompt>    continue prose instead of chatting",
    "  /settings          show the current sampling settings",
    "  /temp 0.9          temperature (lower = safer, higher = wilder)",
    "  /topk 40           keep only the k most likely next tokens (0 = off)",
    "  /topp 0.9          nucleus sampling threshold (/topp off to disable)",
    "  /tokens 300        tokens to generate per prompt (about 4 characters each)",
    "  /seed 42           fix the RNG for reproducible output (/seed off to disable)",
    "  /ppl <text>        perplexity of arbitrary text: how surprised the model is",
    "  /calc 47 + 58      let the model do the arithmetic (not Python)",
    "                     a bare sum works too: type 47 + 58 and press enter",
    "  /search <query>    search the live web: DuckDuckGo answers + Wikipedia",
    "  /wiki <topic>      print the Wikipedia summary for a topic",
    "  /ask <question>    answer a factual question from Wikipedia, with a source",
    "  /reset             restore the startup defaults",
    "  /quit              leave",
    "",
    "anything else is a message: the model replies in the User/Assistant format.",
])


def evaluate_perplexity(
    model: GPT, tokenizer, text: str, device: str
) -> tuple[float, int] | None:
    """Cross-entropy perplexity of a text, averaged over block-sized windows."""
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        return None
    block = model.config.block_size
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(ids) - 1, block):
            chunk = ids[start : start + block + 1]
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            _, loss = model(x, y)
            total += loss.item() * (len(chunk) - 1)
            count += len(chunk) - 1
    return math.exp(total / count), count


def show_settings(settings: Settings, style: Style) -> None:
    top_p = "off" if settings.top_p is None else f"{settings.top_p:.2f}"
    seed = "off" if settings.seed is None else str(settings.seed)
    voice = "on" if settings.speak else "off"
    print(style(
        f"  temperature {settings.temperature:.2f} · top-k {settings.top_k or 'off'} · "
        f"top-p {top_p} · tokens {settings.tokens} · seed {seed} · voice {voice}", DIM))


def continue_text(
    model: GPT,
    tokenizer,
    text: str,
    settings: Settings,
    device: str,
    style: Style,
) -> None:
    try:
        ids = tokenizer.encode(text)
    except KeyError as exc:
        reason = exc.args[0] if exc.args else str(exc)
        print(style(f"  {reason}", RED))
        return
    if len(ids) > model.config.block_size:
        ids = ids[-model.config.block_size :]
        print(style(f"  prompt trimmed to the last {model.config.block_size} tokens", DIM))
    if settings.seed is not None:
        torch.manual_seed(settings.seed)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    produced: list[str] = []
    started = time.time()
    print()
    try:
        stream = model.generate_stream(
            idx, settings.tokens, temperature=settings.temperature,
            top_k=settings.top_k or None, top_p=settings.top_p,
        )
        for token in stream:
            piece = tokenizer.decode([int(token.item())])
            produced.append(piece)
            sys.stdout.write(piece)
            sys.stdout.flush()
    except KeyboardInterrupt:
        print(style("\n  [stopped]", DIM))
    elapsed = time.time() - started
    print()
    if produced:
        rate = len(produced) / max(elapsed, 1e-9)
        print(style(f"  {len(produced)} tokens in {elapsed:.1f}s · {rate:.0f} tok/s", DIM))


def show_hits(hits, style: Style) -> None:
    for index, hit in enumerate(hits, start=1):
        print()
        print(f"  {index}. " + style(hit.title, BOLD) + style(f"  [{hit.source}]", DIM))
        if hit.snippet:
            for line in textwrap.wrap(hit.snippet, 92):
                print("     " + line)
        if hit.url:
            print(style("     " + hit.url, DIM))


def show_summary(topic: str, style: Style) -> None:
    try:
        title, extract, url = web.wiki_summary(topic)
    except web.WebError as exc:
        print(style(f"  {exc}", RED))
        return
    print()
    print("  " + style(title, BOLD))
    for paragraph in extract.split("\n"):
        for line in textwrap.wrap(paragraph, 92):
            print("  " + line)
        print()
    if url:
        print(style("  " + url, DIM))


MATH_INPUT = re.compile(r"^(?:q:\s*)?-?\d+(?:\s*[-+x*]\s*-?\d+)+\s*=?\s*\??$", re.IGNORECASE)
WORD_OPS = {"plus": "+", "minus": "-", "times": "x"}

def parse_math_input(text: str) -> str | None:
    """Turn a typed sum into the model's trained question format, or None."""
    question = text.strip().rstrip("?").strip()
    question = re.sub(r"^(?:what is|what's|calculate|compute)\s+", "", question,
                      flags=re.IGNORECASE)
    question = re.sub(r"\s+(plus|minus|times)\s+",
                      lambda m: f" {WORD_OPS[m.group(1).lower()]} ", question)
    if not MATH_INPUT.match(question):
        return None
    if question.lower().startswith("q:"):
        question = question[2:].strip()
    question = re.sub(r"\s*([-+x*])\s*", r" \1 ", question)
    question = question.replace("*", "x").rstrip("= ").strip()
    return question + " = ?"

def ask_math(model: GPT, tokenizer, question: str, device: str, style: Style) -> str:
    """Ask the model itself to compute, in its trained Q/A format."""
    prompt = f"Q: {question}\nA:"
    try:
        ids = tokenizer.encode(prompt)
    except KeyError as exc:
        print(style(f"  {exc.args[0] if exc.args else exc}", RED))
        return ""
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    pieces: list[str] = []
    with torch.no_grad():
        for token in model.generate_stream(idx, 16, temperature=1.0, top_k=1):
            piece = tokenizer.decode([int(token.item())])
            if "\n" in piece:
                break
            pieces.append(piece)
    answer = "".join(pieces).strip()
    if answer:
        print(f"  {question}  ->  " + style(answer, BOLD))
    else:
        print(style("  the model produced no answer", RED))
    return answer

CHAT_BUDGET = 200




def speak(text: str, settings: Settings) -> None:
    """Say a reply out loud with the macOS voice, if the user asked for it."""
    if not settings.speak or not text:
        return
    try:
        subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


CLOCK_Q = re.compile(
    r"\b(?:what(?:'s| is)? the time|what time is it|current time|"
    r"what(?:'s| is)? the date|what day is (?:it|today)|today'?s date)\b",
    re.IGNORECASE,
)
IDENTITY_Q = re.compile(
    r"\b(?:who are you|what are you|what are u|who r u|what is your name|"
    r"what'?s your name)\b",
    re.IGNORECASE,
)
CAPABILITY_Q = re.compile(
    r"\b(?:what can you do|what do you do|what are you good at)\b",
    re.IGNORECASE,
)
LONG_FORM_Q = re.compile(
    r"\b(?:write|compose|draft|generate)\b[^.?!]*"
    r"\b(?:essay|article|code|program|script|email|letter|report|novel)\b",
    re.IGNORECASE,
)
FACTUAL_Q = re.compile(
    r"^(?:what(?:'s|s)?|who|when|where|which|why|"
    r"how (?:many|much|old|far|tall|big|long|deep|hot|cold)|"
    r"explain|define|tell me about)\b",
    re.IGNORECASE,
)


def route_free_text(text: str) -> str:
    """Pick the cheapest honest answerer: clock, self, wiki, or the model."""
    if LONG_FORM_Q.search(text):
        return "limited"
    if CLOCK_Q.search(text):
        return "clock"
    if IDENTITY_Q.search(text):
        return "identity"
    if CAPABILITY_Q.search(text):
        return "capability"
    if FACTUAL_Q.match(text) and len(text.split()) >= 3:
        return "fact"
    return "chat"


def print_reply(reply: str, style: Style, settings: Settings, history, message: str) -> None:
    for line in textwrap.wrap(reply, 88):
        print("  " + line)
    print()
    speak(reply, settings)
    history.append((message, reply[:400]))


def answer_clock(style: Style, settings: Settings, history, message: str) -> None:
    now = datetime.datetime.now()
    reply = f"It is {now:%H:%M} on {now:%A %d %B %Y}."
    print_reply(reply, style, settings, history, message)
    print(style("  (from the system clock, not the model)", DIM))
    print()


def answer_identity(style: Style, settings: Settings, history, message: str) -> None:
    reply = ("I am mini-gpt: 15.7M parameters, trained from scratch in PyTorch. "
             "I chat, add and multiply, and tell stories. Facts come from "
             "Wikipedia via /ask; I have no clock or news of my own.")
    print_reply(reply, style, settings, history, message)


def answer_capability(style: Style, settings: Settings, history, message: str) -> None:
    reply = ("I can chat, do sums, tell a story, and look up facts from Wikipedia "
             "(/ask <question>). I cannot write essays or code: 15.7M parameters "
             "learned conversation and short stories, not long-form writing.")
    print_reply(reply, style, settings, history, message)


def answer_limited(style: Style, settings: Settings, history, message: str) -> None:
    reply = ("I cannot write an essay, code or a report. I am a 15.7M-parameter "
             "story and chat model; I can tell a story, do a sum, or look up a "
             "fact with /ask.")
    print_reply(reply, style, settings, history, message)


def answer_fact(question: str, history, settings: Settings, style: Style) -> bool:
    """Answer from Wikipedia when the question is about the world."""
    try:
        hits = web.wiki_search(question, limit=1)
        if not hits:
            return False
        title, extract, url = web.wiki_summary(hits[0].title)
    except web.WebError:
        return False
    print(style(f"  {title}", BOLD))
    for line in textwrap.wrap(extract, 88):
        print("  " + line)
    if url:
        print(style(f"  {url}", DIM))
    print(style("  (from Wikipedia: retrieval, not the model's weights)", DIM))
    print()
    speak(extract, settings)
    history.append((question, extract[:400]))
    return True

def chat_prompt(tokenizer, history: list[tuple[str, str]], message: str, budget: int = CHAT_BUDGET) -> str:
    """Format recent turns plus this message as the training transcript."""
    head = f"User: {message}\nAssistant:"
    pieces = [head]
    for user, reply in reversed(history):
        piece = f"User: {user}\nAssistant: {reply}\n"
        candidate = piece + "".join(pieces)
        if len(tokenizer.encode(candidate)) > budget:
            break
        pieces.insert(0, piece)
    return "".join(pieces)


def chat_once(model: GPT, tokenizer, history: list[tuple[str, str]], message: str,
              settings: Settings, device: str, style: Style) -> None:
    """One conversational turn: reply until the model starts a new User line."""
    prompt = chat_prompt(tokenizer, history, message)
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    text = ""
    with torch.no_grad():
        for token in model.generate_stream(
            idx, settings.tokens, temperature=settings.temperature, top_k=settings.top_k
        ):
            text += tokenizer.decode([int(token.item())])
            if "\nUser:" in text:
                text = text.split("\nUser:", 1)[0]
                break
            if "\nAssistant:" in text:
                text = text.split("\nAssistant:", 1)[0]
                break
    reply = text.strip()
    if not reply:
        print(style("  (nothing came back — try /story or /search)", DIM))
        return
    for line in textwrap.wrap(reply, 88):
        print("  " + line)
    print()
    speak(reply, settings)
    history.append((message, reply))
    del history[:-4]

def handle_command(
    line: str,
    settings: Settings,
    initial: Settings,
    model: GPT,
    tokenizer,
    device: str,
    style: Style,
    history: list[tuple[str, str]],
) -> bool:
    """Return False when the user asked to quit."""
    name, _, rest = line.partition(" ")
    rest = rest.strip()
    name = name.lower()

    if name in ("/quit", "/exit", "/q"):
        return False
    if name in ("/help", "/h", "/?"):
        print(style(HELP, DIM))
        return True
    if name == "/settings":
        show_settings(settings, style)
        return True
    if name == "/speak":
        settings.speak = rest.lower() not in ("off", "false", "0", "no")
        print(style(f"  voice {'on' if settings.speak else 'off'}", DIM))
        return True
    if name == "/reset":
        settings.temperature = initial.temperature
        settings.top_k = initial.top_k
        settings.top_p = initial.top_p
        settings.tokens = initial.tokens
        settings.seed = initial.seed
        settings.speak = initial.speak
        history.clear()
        print(style("  defaults restored, conversation cleared", DIM))
        show_settings(settings, style)
        return True
    if name == "/temp":
        try:
            value = float(rest)
            if not 0.05 <= value <= 3.0:
                raise ValueError
        except ValueError:
            print(style("  usage: /temp <0.05..3.0>", RED))
            return True
        settings.temperature = value
        show_settings(settings, style)
        return True
    if name == "/topk":
        try:
            value = int(rest)
            if value < 0:
                raise ValueError
        except ValueError:
            print(style("  usage: /topk <0..vocab> (0 disables)", RED))
            return True
        settings.top_k = value
        show_settings(settings, style)
        return True
    if name == "/topp":
        if rest.lower() in ("off", "none", "0"):
            settings.top_p = None
        else:
            try:
                value = float(rest)
                if not 0.0 < value <= 1.0:
                    raise ValueError
            except ValueError:
                print(style("  usage: /topp <0..1> or /topp off", RED))
                return True
            settings.top_p = value
        show_settings(settings, style)
        return True
    if name == "/tokens":
        try:
            value = int(rest)
            if not 1 <= value <= 5000:
                raise ValueError
        except ValueError:
            print(style("  usage: /tokens <1..5000>", RED))
            return True
        settings.tokens = value
        show_settings(settings, style)
        return True
    if name == "/seed":
        if rest.lower() in ("off", "none", "random"):
            settings.seed = None
        else:
            try:
                settings.seed = int(rest)
            except ValueError:
                print(style("  usage: /seed <int> or /seed off", RED))
                return True
        show_settings(settings, style)
        return True
    if name == "/ppl":
        if not rest:
            print(style("  usage: /ppl <some text to score>", RED))
            return True
        try:
            result = evaluate_perplexity(model, tokenizer, rest, device)
        except KeyError as exc:
            reason = exc.args[0] if exc.args else str(exc)
            print(style(f"  {reason}", RED))
            return True
        if result is None:
            print(style("  need at least two tokens", RED))
            return True
        ppl, count = result
        print(style(f"  perplexity {ppl:.2f} over {count} tokens "
                    f"(lower = more familiar to the model)", DIM))
        return True

    if name == "/calc":
        if not rest:
            print(style("  usage: /calc 47 + 58", RED))
            return True
        speak(ask_math(model, tokenizer, rest, device, style), settings)
        return True
    if name == "/story":
        if not rest:
            print(style("  usage: /story Once upon a time", RED))
            return True
        continue_text(model, tokenizer, rest, settings, device, style)
        return True
    if name in ("/search", "/web"):
        if not rest:
            print(style("  usage: /search <query>", RED))
            return True
        print(style("  searching the web ...", DIM), flush=True)
        try:
            hits = web.search(rest, limit=4)
        except web.WebError as exc:
            print(style(f"  {exc}", RED))
            return True
        show_hits(hits, style)
        return True
    if name in ("/wiki", "/wikipedia"):
        if not rest:
            print(style("  usage: /wiki <topic>", RED))
            return True
        print(style("  fetching the summary ...", DIM), flush=True)
        show_summary(rest, style)
        return True
    if name == "/ask":
        if not rest:
            print(style("  usage: /ask <question>", RED))
            return True
        print(style("  looking it up ...", DIM), flush=True)
        if not answer_fact(rest, history, settings, style):
            print(style(f"  nothing found for {rest!r} — try /search", RED))
        return True

    print(style(f"  unknown command {name!r} — try /help", RED))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/model.pt")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--tokens", type=int, default=220)
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colours")
    args = parser.parse_args()

    style = Style(sys.stdout.isatty() and not args.no_color)
    try:
        model, tokenizer, device = GPT.from_checkpoint(args.checkpoint, device=args.device)
    except FileNotFoundError:
        print(style(f"checkpoint not found: {args.checkpoint}", RED))
        print(style("train one first:  make train", DIM))
        raise SystemExit(1)

    settings = Settings(temperature=args.temperature, top_k=args.top_k, tokens=args.tokens)
    initial = Settings(**vars(settings))
    meta = getattr(model, "checkpoint_meta", {})
    detail = (f"{model.num_parameters(exclude_positions=True) / 1e6:.2f}M params · "
              f"vocab {tokenizer.vocab_size} · {device}")
    if meta.get("val_loss") is not None:
        detail += f" · val loss {meta['val_loss']:.3f} @ iter {meta.get('iter', '?')}"

    print()
    print("  " + style("mini-gpt playground", BOLD))
    print(style(f"  {args.checkpoint}", DIM))
    print(style(f"  {detail}", DIM))
    build = datetime.datetime.fromtimestamp(Path(__file__).stat().st_mtime)
    print(style(f"  build {build:%Y-%m-%d %H:%M}", DIM))
    print(style("  chat, sums and stories by the model · facts looked up on Wikipedia", DIM))
    print(style("  /ask forces a lookup · /story <prompt> continues prose · ctrl-c stops", DIM))
    print()

    history: list[tuple[str, str]] = []

    while True:
        try:
            line = input(style("» ", CYAN)).strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(
                line, settings, initial, model, tokenizer, device, style, history
            ):
                break
            continue
        question = parse_math_input(line)
        if question is not None:
            speak(ask_math(model, tokenizer, question, device, style), settings)
            continue
        kind = route_free_text(line)
        if kind == "clock":
            answer_clock(style, settings, history, line)
            continue
        if kind == "identity":
            answer_identity(style, settings, history, line)
            continue
        if kind == "capability":
            answer_capability(style, settings, history, line)
            continue
        if kind == "limited":
            answer_limited(style, settings, history, line)
            continue
        if kind == "fact" and answer_fact(line, history, settings, style):
            continue
        chat_once(model, tokenizer, history, line, settings, device, style)

    print(style("bye", DIM))


if __name__ == "__main__":
    main()