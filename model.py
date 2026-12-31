import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, n_head: int, n_layer: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.output_layer = nn.Linear(n_embd, vocab_size)

        self.blocks = nn.Sequential(
            *[Block(n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=dropout) for _ in range(n_layer)]
        )
        self.final_norm = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor): # x: (B, T)
        T = x.shape[1]
        token_vectors = self.token_embedding(x)
        position_ids = torch.arange(T, device=x.device)
        position_vectors = self.position_embedding(position_ids)
        hidden = token_vectors + position_vectors
        hidden = self.blocks(hidden)
        return self.output_layer(self.final_norm(hidden))

    @torch.no_grad()
    def generate(self, x: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None): # x: (B, T)
        if temperature <= 0.0:
            raise ValueError("Temperature must be greater than 0.")
        if top_k is None or top_k >= self.vocab_size:
            top_k = self.vocab_size
        elif top_k <= 0:
            raise ValueError("Top_k must be at least 1.")

        was_training = self.training
        self.eval()

        for _ in range(max_new_tokens):
            scores = self(x[:, -self.block_size:])
            last = scores[:, -1, :] / temperature

            k = torch.topk(last, k=top_k, dim=-1)
            threshold = k.values[:, -1:]
            masked = last.masked_fill(last < threshold, -torch.inf)

            probs = F.softmax(masked, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            x = torch.cat((x, next_id), dim=1)

        self.train(was_training)
        return x

class Head(nn.Module):
    mask: torch.Tensor

    def __init__(self, head_size: int, n_embd: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.head_size = head_size

        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor): # x: (B, T, n_embd)
        query_vectors = self.query(x)
        key_vectors = self.key(x)
        value_vectors = self.value(x)

        scores = query_vectors @ key_vectors.transpose(1, 2)
        scaled = scores * (1/math.sqrt(self.head_size))
        weights = scaled.masked_fill(self.mask[:scaled.shape[1], :scaled.shape[2]] == 0, -torch.inf)
        weights = F.softmax(weights, dim=-1)
        dropped = self.dropout(weights)

        return dropped @ value_vectors

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        assert n_embd % n_head == 0, f"n_embd ({n_embd}) must divide evenly be n_head ({n_head})"
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            Head(head_size, n_embd, block_size, dropout) for _ in range(n_head)
        ])
        self.mixing = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor): # x: (B, T, n_embd)
        joined = torch.cat([head(x) for head in self.heads], dim=-1)
        mixed = self.mixing(joined)
        return self.dropout(mixed)

class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor): # x: (B, T, n_embd)
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.feed_forward = FeedForward(n_embd, dropout)

        self.attention_norm = nn.LayerNorm(n_embd)
        self.feed_forward_norm = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor): # x: (B, T, n_embd)
        hidden = x + self.attention(self.attention_norm(x))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))
