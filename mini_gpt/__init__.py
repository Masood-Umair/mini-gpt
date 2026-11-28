"""A minimal, readable GPT (decoder-only transformer) implementation."""

from mini_gpt.model import GPT, GPTConfig
from mini_gpt.tokenizer import CharTokenizer

__all__ = ["GPT", "GPTConfig", "CharTokenizer"]
__version__ = "0.1.0"
