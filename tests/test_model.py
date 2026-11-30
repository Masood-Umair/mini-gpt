from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from mini_gpt.data import load_corpus
from mini_gpt.model import GPT, GPTConfig
from mini_gpt.tokenizer import CharTokenizer


def tiny_config(**overrides) -> GPTConfig:
    cfg = dict(vocab_size=17, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    cfg.update(overrides)
    return GPTConfig(**cfg)


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    ids = tok.encode("hello")
    assert tok.decode(ids) == "hello"
    assert tok.vocab_size == 8
    assert ids == [tok.stoi[c] for c in "hello"]


def test_tokenizer_rejects_unknown_chars():
    tok = CharTokenizer.from_text("abc")
    try:
        tok.encode("abz")
    except KeyError:
        return
    raise AssertionError("expected KeyError for out-of-vocabulary character")


def test_forward_shapes_and_loss():
    model = GPT(tiny_config())
    x = torch.randint(0, 17, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, 17)
    assert loss.item() > 0


def test_causality():
    """Changing future tokens must never change logits at earlier positions."""
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    x = torch.randint(0, 17, (1, 16))
    with torch.no_grad():
        logits_a, _ = model(x, x)
        y = x.clone()
        y[0, 8:] = torch.randint(0, 17, (8,))
        logits_b, _ = model(y, y)
    assert torch.allclose(logits_a[0, :8], logits_b[0, :8], atol=1e-6)
    assert (logits_a[0, 8:] - logits_b[0, 8:]).abs().max() > 1e-4


def test_rejects_long_context():
    model = GPT(tiny_config())
    try:
        model(torch.randint(0, 17, (1, 17)))
    except ValueError:
        return
    raise AssertionError("expected ValueError for context longer than block_size")


def test_generate_length_and_vocab():
    model = GPT(tiny_config()).eval()
    idx = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(idx, 12, temperature=0.8, top_k=5)
    assert out.shape == (1, 13)
    assert out.max().item() < 17


def test_overfits_a_tiny_corpus():
    """A model that cannot memorise 64 tokens of text is broken."""
    torch.manual_seed(0)
    toks = torch.randint(0, 17, (1, 65))
    model = GPT(tiny_config(block_size=64))
    opt = model.configure_optimizers(0.0, 3e-2, (0.9, 0.99), "cpu")
    x, y = toks[:, :-1], toks[:, 1:]
    first = last = None
    for step in range(150):
        _, loss = model(x, y)
        if step == 0:
            first = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
    assert last < first * 0.5, f"loss did not drop enough: {first:.3f} -> {last:.3f}"


def test_corpus_split():
    text = "the quick brown fox jumps over the lazy dog. " * 40
    path = Path(tempfile.mkdtemp()) / "tiny.txt"
    path.write_text(text, encoding="utf-8")
    train, val, tok = load_corpus(path, block_size=8, val_fraction=0.2)
    assert len(train) > 0 and len(val) > 0
    x, y = train[0]
    assert x.shape == (8,) and y.shape == (8,)
    assert torch.equal(x[1:], y[:-1])
    assert tok.decode(tok.encode("the quick")) == "the quick"
def test_generate_stream_yields_one_token_at_a_time():
    model = GPT(tiny_config()).eval()
    idx = torch.zeros((1, 1), dtype=torch.long)
    tokens = list(model.generate_stream(idx, 6, temperature=1.0, top_k=17))
    assert len(tokens) == 6
    assert all(t.shape == (1, 1) for t in tokens)
    assert model.generate(idx, 6, temperature=1.0, top_k=17).shape == (1, 7)


def test_evaluate_perplexity():
    from mini_gpt.play import evaluate_perplexity

    model = GPT(tiny_config()).eval()
    tok = CharTokenizer.from_text("abc")
    result = evaluate_perplexity(model, tok, "abcabc", "cpu")
    assert result is not None
    ppl, count = result
    assert ppl > 0 and count == 5


def test_bpe_roundtrip_is_lossless():
    from mini_gpt.bpe import BPETokenizer

    sample = "Once upon a time, there was a little girl. " * 40
    tok = BPETokenizer.train(sample, vocab_size=320)
    text = "Once upon a time, a dog barked — twice!"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.vocab_size <= 320
    assert len(ids) < len(text)  # merges must shorten it


def test_bpe_handles_text_it_never_saw():
    from mini_gpt.bpe import BPETokenizer

    tok = BPETokenizer.train("the cat sat on the mat. " * 50, vocab_size=300)
    odd = "Zürich — 42 \u00e9\u00e8 \u2603"
    assert tok.decode(tok.encode(odd)) == odd


def test_bpe_state_roundtrip():
    from mini_gpt.bpe import BPETokenizer

    tok = BPETokenizer.train("hello world hello there " * 30, vocab_size=280)
    clone = BPETokenizer.from_state(tok.state())
    assert clone.encode("hello world") == tok.encode("hello world")
    assert clone.vocab_size == tok.vocab_size


def test_checkpoint_stores_its_tokenizer():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        chars = list("abcdefghijklmnopqrstuvwxyz ,.")  # 29 symbols
        cfg = tiny_config(vocab_size=len(chars))
        model = GPT(cfg)
        torch.save(
            {
                "model": model.state_dict(),
                "config": vars(cfg),
                "tokenizer": {"type": "char", "chars": chars},
                "iter": 7,
                "val_loss": 1.25,
            },
            path,
        )
        _, tokenizer, _ = GPT.from_checkpoint(path, device="cpu")
        assert tokenizer.vocab_size == len(chars)
        assert tokenizer.decode(tokenizer.encode("abc")) == "abc"


def test_digit_split_keeps_arithmetic_digit_aligned():
    """BPE on numeric text glues digits; the flag must undo that."""
    from mini_gpt.bpe import BPETokenizer

    text = "12 34 12 34 12 34 12 34 " * 40
    plain = BPETokenizer.train(text, vocab_size=280)
    assert any(len(v) > 1 and v.isdigit() for v in plain.vocab), "expected a digit merge"

    split = BPETokenizer.train(text, vocab_size=280)
    split.set_digit_split(True)
    ids = split.encode("12")
    assert len(ids) == 2
    assert split.decode(ids) == "12"

    restored = BPETokenizer.from_state(split.state())
    assert restored.digit_split is True
    assert len(restored.encode("12")) == 2


def test_playground_recognises_typed_arithmetic():
    """A typed sum should be answered, not continued as prose."""
    from mini_gpt.play import parse_math_input

    assert parse_math_input("1+1") == "1 + 1 = ?"
    assert parse_math_input("Q: 47 + 58 = ?") == "47 + 58 = ?"
    assert parse_math_input("What is 275 plus 153?") == "275 + 153 = ?"
    assert parse_math_input("12 x 5") == "12 x 5 = ?"
    assert parse_math_input("what is 47 - 44") == "47 - 44 = ?"
    assert parse_math_input("hi") is None
    assert parse_math_input("story about a dog") is None


def test_chat_prompt_keeps_recent_turns_within_budget():
    """The transcript must end with Assistant: and fit the context window."""
    from mini_gpt.play import chat_prompt

    class FourCharsPerToken:
        def encode(self, text: str) -> list[int]:
            return [0] * max(1, len(text) // 4)

    history = [(f"question {i}", f"answer {i}") for i in range(30)]
    prompt = chat_prompt(FourCharsPerToken(), history, "and now?", budget=80)
    assert prompt.endswith("Assistant:")
    assert "User: and now?" in prompt
    assert len(FourCharsPerToken().encode(prompt)) <= 80
    assert "question 0" not in prompt
    assert "answer 29" in prompt




def test_free_text_routing() -> None:
    from mini_gpt.play import route_free_text

    assert route_free_text("what time is it") == "clock"
    assert route_free_text("what's the date") == "clock"
    assert route_free_text("what are u") == "identity"
    assert route_free_text("how are you") == "chat"
    assert route_free_text("who wrote hamlet") == "fact"
    assert route_free_text("what is the meaning of life") == "fact"
    assert route_free_text("write me an essay on the political state of the world") == "limited"
    assert route_free_text("tell me a story about a cat") == "chat"
