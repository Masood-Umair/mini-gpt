"""A small GPT-2 style decoder-only transformer, written to be read.

Architecture:
    token embedding + learned position embedding
    -> N x [ LayerNorm -> causal self-attention -> residual
             LayerNorm -> MLP -> residual ]
    -> LayerNorm -> linear head (weights tied to the token embedding)

Every block uses pre-normalisation and residual connections, which is what
makes deep stacks trainable. Attention is computed with PyTorch's fused
scaled_dot_product_attention so the model is fast on CPU, CUDA and MPS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128      # maximum context length in tokens
    n_layer: int = 6           # number of transformer blocks
    n_head: int = 6            # attention heads per block
    n_embd: int = 192          # hidden width
    dropout: float = 0.0
    bias: bool = False         # bias terms in linear layers

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )


class CausalSelfAttention(nn.Module):
    """Multi-head attention where every token can only see itself and the past."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # One fused projection produces queries, keys and values together.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network (4x expansion, GELU)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN transformer block: attention then MLP, each with a residual."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """The full language model: predicts the next token for every position."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying
        self.apply(self._init_weights)
        # Scale residual output projections down by 1/sqrt(2 * n_layer).
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, exclude_positions: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if exclude_positions:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (logits, loss). Loss is None when no targets are given."""
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.config.block_size}"
            )
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        x = self.transformer.drop(
            self.transformer.wte(idx) + self.transformer.wpe(pos)
        )
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            return logits, loss
        # Inference shortcut: only the last position is needed.
        logits = self.lm_head(x[:, [-1], :])
        return logits, None

    def configure_optimizers(
        self, weight_decay: float, learning_rate: float, betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        """AdamW with weight decay applied only to matrices, not to norms/biases."""
        decay, no_decay = [], []
        for _, param in self.named_parameters():
            if not param.requires_grad:
                continue
            (decay if param.dim() >= 2 else no_decay).append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda"
        return torch.optim.AdamW(
            groups, lr=learning_rate, betas=betas, fused=fused
        )

    @staticmethod
    def _pick_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.9,
        top_k: int | None = 40,
        top_p: float | None = None,
    ):
        """Yield the continuation one token at a time, for streaming UIs.

        Yields
        ------
        torch.Tensor shaped (batch, 1), so a caller can decode and print each
        character as soon as it exists.
        """
        with torch.no_grad():
            self.eval()
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.block_size :]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :] / max(temperature, 1e-8)
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    kth = torch.topk(logits, k).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    ordered, order = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(ordered, dim=-1)
                    cumulative = probs.cumsum(dim=-1)
                    remove = cumulative - probs > top_p
                    ordered = ordered.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, order, ordered)
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
                yield idx_next

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.9,
        top_k: int | None = 40,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling with temperature, top-k and/or nucleus (top-p)."""
        for token in self.generate_stream(
            idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p
        ):
            idx = torch.cat((idx, token), dim=1)
        return idx

    @classmethod
    def from_checkpoint(cls, path, device=None):
        """Load a model and its tokenizer from a training checkpoint."""
        from pathlib import Path

        from mini_gpt.bpe import BPETokenizer, tokenizer_from_state

        device = device or cls._pick_device()
        ckpt = torch.load(Path(path), map_location=device)
        model = cls(GPTConfig(**ckpt["config"]))
        model.checkpoint_meta = {
            "iter": ckpt.get("iter"),
            "val_loss": ckpt.get("val_loss"),
        }
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        state = ckpt.get("tokenizer") or {"type": "char", "chars": ckpt["chars"]}
        tokenizer = tokenizer_from_state(state)
        return model, tokenizer, device
