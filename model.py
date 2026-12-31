import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_batch, tokenizer

class Model(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, x: torch.Tensor): # x: (B, T)
        return self.token_embedding(x)

if __name__ == "__main__":
    for i in range(20):
        torch.manual_seed(i)
        B, T, BATCHES = 64, 64, 20
        model = Model(tokenizer.vocab_size)
        losses = []

        for _ in range(BATCHES):
            x, y = get_batch("train", B, T)
            logits = model(x)

            logits_flat = logits.flatten(0, 1)
            targets_flat = y.flatten()

            loss = F.cross_entropy(logits_flat, targets_flat)
            losses.append(loss.item())

        print(losses)
