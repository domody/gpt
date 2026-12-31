import torch
from pathlib import Path
from tokenizer import Tokenizer
from model import Model

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Device: {device}")

BASE_DIR = Path(__file__).resolve().parent
checkpoint_path = BASE_DIR / "checkpoints" / "dropout.pt"

saved = torch.load(checkpoint_path, map_location=device)

tokenizer = Tokenizer(saved["chars"])
model = Model(tokenizer.vocab_size, n_embd=saved["n_embd"], n_head=saved["n_head"], n_layer=saved["n_layer"], block_size=saved["block_size"], dropout=saved["dropout"])
model.to(device)
model.load_state_dict(saved["weights"])
model.eval()
while True:
    prompt = input("Prompt: ")

    try:
        encoded = tokenizer.encode(prompt)
    except ValueError as error:
        print(f"Something went wrong...\n{error}")
        continue

    if encoded == []:
        encoded = [0]

    tensor = torch.tensor([encoded], dtype=torch.int64, device=device)
    generated = model.generate(tensor, 300)
    decoded = tokenizer.decode(generated[0].tolist())
    print(decoded)
