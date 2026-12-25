"""The Transformer of "Attention Is All You Need" (Vaswani et al., 2017), pre-norm variant.

Shapes: B = batch, S = source length, T = target length, D = d_model, H = heads.
Masks are boolean, True = "may be attended to".
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def make_source_mask(source: Tensor, pad_id: int) -> Tensor:
    """(B, S) token ids -> (B, 1, 1, S): hide the padding."""
    return (source != pad_id)[:, None, None, :]


def make_target_mask(target: Tensor, pad_id: int) -> Tensor:
    """(B, T) token ids -> (B, 1, T, T): hide the padding and every later position."""
    length = target.size(1)
    causal = torch.ones(length, length, dtype=torch.bool, device=target.device).tril()
    return (target != pad_id)[:, None, None, :] & causal


class PositionalEncoding(nn.Module):
    """Adds sin/cos position signals to the embeddings, which are first scaled by sqrt(D)."""

    def __init__(self, d_model: int, dropout: float, max_length: int = 200) -> None:
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_length, dtype=torch.float).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_length, d_model)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: Tensor, start: int = 0) -> Tensor:
        end = start + x.size(1)
        if end > self.table.size(0):
            raise ValueError(f"sequence of {end} tokens is longer than the maximum of {self.table.size(0)}")
        return self.dropout(x * self.scale + self.table[start:end])


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads, self.d_head = heads, d_model // heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.weights: Tensor | None = None  # the last attention map (B, H, query, key), kept for plotting

    def _split(self, x: Tensor) -> Tensor:
        return x.view(x.size(0), -1, self.heads, self.d_head).transpose(1, 2)

    def project(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Keys and values of `memory`, (B, H, length, D / H) each."""
        return self._split(self.key(memory)), self._split(self.value(memory))

    def attend(self, query: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
        q = self._split(self.query(query))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = scores.softmax(dim=-1)
        self.weights = weights.detach()
        context = (self.dropout(weights) @ v).transpose(1, 2).flatten(2)
        return self.output(context)

    def forward(self, query: Tensor, memory: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.attend(query, *self.project(memory), mask)


class FeedForward(nn.Sequential):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(d_model, heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norms = nn.ModuleList(nn.LayerNorm(d_model, eps=1e-6) for _ in range(2))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        y = self.norms[0](x)
        x = x + self.dropout(self.attention(y, y, mask))
        return x + self.dropout(self.feed_forward(self.norms[1](x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norms = nn.ModuleList(nn.LayerNorm(d_model, eps=1e-6) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, memory: Tensor, source_mask: Tensor, target_mask: Tensor) -> Tensor:
        y = self.norms[0](x)
        x = x + self.dropout(self.self_attention(y, y, target_mask))
        x = x + self.dropout(self.cross_attention(self.norms[1](x), memory, source_mask))
        return x + self.dropout(self.feed_forward(self.norms[2](x)))

    def step(self, x: Tensor, cache: dict[str, tuple[Tensor, Tensor]], source_mask: Tensor) -> Tensor:
        """Process one new token (B, 1, D). The keys and values of the earlier tokens come from `cache` instead of being recomputed."""
        y = self.norms[0](x)
        k, v = self.self_attention.project(y)
        if "self" in cache:
            k, v = torch.cat([cache["self"][0], k], dim=2), torch.cat([cache["self"][1], v], dim=2)
        cache["self"] = (k, v)
        x = x + self.self_attention.attend(y, k, v)
        x = x + self.cross_attention.attend(self.norms[1](x), *cache["cross"], source_mask)
        return x + self.feed_forward(self.norms[2](x))


class Transformer(nn.Module):
    def __init__(self, source_vocab: int, target_vocab: int, d_model: int = 512, layers: int = 6, heads: int = 8,
                 d_ff: int = 2048, dropout: float = 0.1, max_length: int = 200, shared: bool = False) -> None:
        """`shared`: one table for the source embedding, the target embedding and the output layer (section 3.4 of the paper)."""
        super().__init__()
        if shared and source_vocab != target_vocab:
            raise ValueError("a shared embedding needs the same vocabulary on both sides")
        self.source_embedding = nn.Embedding(source_vocab, d_model)
        self.target_embedding = nn.Embedding(target_vocab, d_model)
        self.position = PositionalEncoding(d_model, dropout, max_length)
        self.encoder = nn.ModuleList(EncoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers))
        self.encoder_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.decoder_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.generator = nn.Linear(d_model, target_vocab)
        if shared:
            self.target_embedding.weight = self.generator.weight = self.source_embedding.weight
            nn.init.normal_(self.source_embedding.weight, std=d_model ** -0.5)  # the embeddings are multiplied by sqrt(D) later

    def encode(self, source: Tensor, source_mask: Tensor) -> Tensor:
        x = self.position(self.source_embedding(source))
        for layer in self.encoder:
            x = layer(x, source_mask)
        return self.encoder_norm(x)

    def decode(self, target: Tensor, memory: Tensor, source_mask: Tensor, target_mask: Tensor) -> Tensor:
        x = self.position(self.target_embedding(target))
        for layer in self.decoder:
            x = layer(x, memory, source_mask, target_mask)
        return self.decoder_norm(x)

    def start_cache(self, memory: Tensor) -> list[dict[str, tuple[Tensor, Tensor]]]:
        return [{"cross": layer.cross_attention.project(memory)} for layer in self.decoder]

    def decode_step(self, token: Tensor, position: int, cache: list[dict], source_mask: Tensor) -> Tensor:
        """Logits (B, target_vocab) after feeding the token ids (B,) at `position`. Same result as `decode`, for inference only."""
        x = self.position(self.target_embedding(token.unsqueeze(1)), start=position)
        for layer, layer_cache in zip(self.decoder, cache):
            x = layer.step(x, layer_cache, source_mask)
        return self.generator(self.decoder_norm(x[:, 0]))

    def forward(self, source: Tensor, target: Tensor, source_mask: Tensor, target_mask: Tensor) -> Tensor:
        """Logits (B, T, target_vocab)."""
        return self.generator(self.decode(target, self.encode(source, source_mask), source_mask, target_mask))
