import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, block_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.output_layer = nn.Linear(n_embd, vocab_size)

    def forward(self, x: torch.Tensor): # x: (B, T)
        T = x.shape[1]
        token_vectors = self.token_embedding(x)
        position_ids = torch.arange(T, device=x.device)
        position_vectors = self.position_embedding(position_ids)
        combined = token_vectors + position_vectors
        return self.output_layer(combined)

    @torch.no_grad()
    def generate(self, x: torch.Tensor, max_new_tokens: int): # x: (B, T)
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            scores = self(x[:, -self.block_size:])
            last = scores[:, -1, :]
            probs = F.softmax(last, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            x = torch.cat((x, next_id), dim=1)
        self.train(was_training)
        return x

if __name__ == "__main__":
    from data import get_batch, tokenizer

    for i in range(20):
        torch.manual_seed(i)
        B, T, BATCHES = 64, 64, 20
        model = Model(tokenizer.vocab_size, 32, T)
        losses = []

        for _ in range(BATCHES):
            x, y = get_batch("train", B, T)
            logits = model(x)

            logits_flat = logits.flatten(0, 1)
            targets_flat = y.flatten()

            loss = F.cross_entropy(logits_flat, targets_flat)
            losses.append(loss.item())

        print(losses)
