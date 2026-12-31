from pathlib import Path
import torch
from tokenizer import Tokenizer

CUT_OFF = 0.9
BASE_DIR = Path(__file__).resolve().parent
input_path = BASE_DIR / "data" / "input.txt"

with open(input_path, "r", encoding="utf-8") as file:
    data = file.read()

tokenizer = Tokenizer.from_file()
encoded = tokenizer.encode(data)

N = len(encoded)
cutoff_index = int(N * CUT_OFF)

splits = {
    "train": torch.tensor(encoded[:cutoff_index]),
    "val": torch.tensor(encoded[cutoff_index:])
}

def get_batch(split: str, B: int, T: int, device: torch.device = torch.device("cpu")):
    d = splits[split]
    starts = torch.randint(len(d) - T, (B, ))
    x_list = [d[i : i + T] for i in starts]
    y_list = [d[i + 1: i + T + 1] for i in starts]


    return (torch.stack(x_list).to(device), torch.stack(y_list).to(device))


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, BATCHES = 32, 8, 1000

    for split in splits:
        for _ in range(BATCHES):
            x, y = get_batch(split, B, T)
            assert x.shape == y.shape == (B, T), (split, x.shape, y.shape)
            assert torch.equal(x[:, 1:], y[:, :-1]), f"shift broken in {split}"

    x, y = get_batch("train", 1, 64)
    print(x)
    print(y)
    print("x:", repr(tokenizer.decode(x[0].tolist())))
    print("y:", repr(tokenizer.decode(y[0].tolist())))

    real = dict(splits)
    L = 50
    splits["train"] = torch.arange(L)
    top = 0
    for _ in range(BATCHES):
        x, y = get_batch("train", B, T)
        assert x.shape == y.shape == (B, T), (x.shape, y.shape)
        assert torch.equal(y, x + 1), "y != x + 1"
        assert y.max() < L, "index ran off the end"
        top = max(top, int(y.max()))
    assert top == L - 1, f"last window never drawn (max seen {top}, want {L - 1})"
    splits.update(real)

    print("all checks passed")
