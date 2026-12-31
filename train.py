from model import Model
from data import tokenizer, get_batch
import torch
from torch.optim import AdamW
import torch.nn.functional as F

torch.manual_seed(0)

LEARNING_RATE = 1e-2
B, T, SPLIT, STEPS = 64, 64, "train", 3000

model = Model(tokenizer.vocab_size)
optimizer = AdamW(model.parameters(), LEARNING_RATE)

for step in range(STEPS):
    x, y = get_batch(SPLIT, B, T)
    logits = model(x)

    logits_flat = logits.flatten(0, 1)
    targets_flat = y.flatten()

    loss = F.cross_entropy(logits_flat, targets_flat)

    if step % 300 == 0 or step == STEPS - 1:
        print(f"Step {step}: {loss.item()}")

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
