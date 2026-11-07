# eval_ckpt.py  -  checkpoint se final validation loss nikaalo
import sys
import numpy as np
import torch
from model import GPT, GPTConfig

device = "mps" if torch.backends.mps.is_available() else "cpu"
name = sys.argv[1]
ckpt = torch.load(f"checkpoints/{name}.pt", map_location=device)
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

tokens = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
B, T, STEPS = 16, 256, 20          # train.py jaisa hi
total = 0.0
with torch.no_grad():
    for i in range(STEPS):
        buf = torch.from_numpy(tokens[i*B*T : i*B*T + B*T + 1].astype(np.int64))
        x, y = buf[:-1].view(B, T).to(device), buf[1:].view(B, T).to(device)
        _, loss = model(x, y)
        total += loss.item()
print(f"{name} | step {ckpt['step']} | val loss {total/STEPS:.4f}")