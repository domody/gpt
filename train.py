import time
import torch
from torch.optim import AdamW
import torch.nn.functional as F
from pathlib import Path
from model import Model
from data import tokenizer, get_batch

torch.manual_seed(0)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Device: {device}")

LEARNING_RATE = 3e-4
B, T, STEPS, EVAL_BATCHES = 64, 256, 5000, 200
N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE, DROPOUT = 384, 6, 6, T, 0.2
model = Model(tokenizer.vocab_size, n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER, block_size=BLOCK_SIZE, dropout=DROPOUT)
model.to(device)
optimizer = AdamW(model.parameters(), LEARNING_RATE)
print(sum(param.numel() for param in model.parameters()))

@torch.no_grad()
def estimate_loss(split: str):
    model.eval()
    losses = []

    for _ in range(EVAL_BATCHES):
        x, y = get_batch(split, B, T, device)
        logits = model(x)

        logits_flat = logits.flatten(0, 1)
        targets_flat = y.flatten()

        loss = F.cross_entropy(logits_flat, targets_flat)
        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)

start = time.perf_counter()
for step in range(STEPS):
    x, y = get_batch("train", B, T, device)
    logits = model(x)

    logits_flat = logits.flatten(0, 1)
    targets_flat = y.flatten()

    loss = F.cross_entropy(logits_flat, targets_flat)

    if step % 500 == 0 or step == STEPS - 1:
        train_estimate = estimate_loss("train")
        val_estimate = estimate_loss("val")
        print(f"[Step {step}]\nTrain: {train_estimate}\nVal: {val_estimate}")

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

if device.type == "cuda":
    torch.cuda.synchronize()
print(f"Time on {device}: {time.perf_counter() - start:.1f}s")

BASE_DIR = Path(__file__).resolve().parent
checkpoint_dir = BASE_DIR / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / "full.pt"

save = {
    "weights": model.state_dict(),
    "vocab_size": model.vocab_size,
    "n_embd": N_EMBD,
    "n_head": N_HEAD,
    "n_layer": N_LAYER,
    "block_size": BLOCK_SIZE,
    "dropout": DROPOUT,
    "chars": tokenizer.unique_chars,
}

torch.save(save, checkpoint_path)
