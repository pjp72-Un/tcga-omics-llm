"""A small transformer over token ids of shape (batch, seq_len)."""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    """Sizes of the model. ``vocab_size`` and ``n_bins`` come from the tokeniser."""

    vocab_size: int
    seq_len: int
    n_bins: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.1
    causal: bool = False
    bottleneck: bool = False


class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product self-attention with an optional causal mask."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.causal = config.causal

        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq, d_model) -> (batch, heads, seq, head_dim)."""
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = x.shape
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.causal:
            allowed = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        mixed = (weights @ v).transpose(1, 2).reshape(batch, seq, d_model)
        # Dropout on the seq x seq attention weights is slow on CPU, so it is
        # applied to the output instead.
        return self.dropout(self.out(mixed))


class MLP(nn.Module):
    """Position-wise feed-forward layer."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, 4 * config.d_model),
            nn.GELU(),
            nn.Linear(4 * config.d_model, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm attention and MLP, each with a residual connection."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = MultiHeadSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class BottleneckDecoder(nn.Module):
    """Rebuild every slot from the CLS vector and a learned per-slot query."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.query = nn.Embedding(config.seq_len, config.d_model)
        self.net = nn.Sequential(
            nn.Linear(2 * config.d_model, 4 * config.d_model),
            nn.GELU(),
            nn.Linear(4 * config.d_model, config.d_model),
        )
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, summary: torch.Tensor) -> torch.Tensor:
        """(batch, d_model) -> (batch, seq_len, d_model)."""
        batch = summary.shape[0]
        seq_len = self.query.num_embeddings
        queries = self.query.weight.expand(batch, seq_len, -1)
        summaries = summary[:, None, :].expand(batch, seq_len, -1)
        return self.norm(self.net(torch.cat([summaries, queries], dim=-1)))


class OmicsTransformer(nn.Module):
    """Embed the tokens, run the blocks, predict a value bin for every slot."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.value_embedding = nn.Embedding(config.vocab_size, config.d_model)
        # Each feature has a fixed slot, so this doubles as the position embedding.
        self.feature_embedding = nn.Embedding(config.seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.decoder = BottleneckDecoder(config) if config.bottleneck else None
        self.head = nn.Linear(config.d_model, config.n_bins)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module: nn.Module) -> None:
        """Small normal weights and zero biases."""
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Return each slot's final vector, shape (batch, seq_len, d_model)."""
        slots = torch.arange(ids.shape[1], device=ids.device)
        x = self.value_embedding(ids) + self.feature_embedding(slots)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Return bin logits for every slot, shape (batch, seq_len, n_bins)."""
        x = self.hidden(ids)
        if self.decoder is not None:
            x = self.decoder(x[:, 0])
        return self.head(x)

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())
