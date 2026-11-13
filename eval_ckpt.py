"""
eval_ckpt.py - Validation loss and perplexity of saved checkpoints.

Uses exactly the same validation batches as train.py (the first 20 batches of
16 x 256 tokens), so the numbers match the final val_loss in the training logs.
Runs that differ only by seed (mha, mha_s42, mha_s7) are also summarised as mean +/- std.

    python eval_ckpt.py                 # every checkpoint in checkpoints/
    python eval_ckpt.py mha mqa         # only these runs
"""
import os, re, sys, math, statistics

import numpy as np
import torch
from model import GPT, GPTConfig

device = "mps" if torch.backends.mps.is_available() else "cpu"
B, T, STEPS = 16, 256, 20          # same as train.py


@torch.no_grad()
def val_loss(model, tokens):
    total = 0.0
    for i in range(STEPS):
        buf = torch.from_numpy(tokens[i * B * T: i * B * T + B * T + 1].astype(np.int64))
        x, y = buf[:-1].view(B, T).to(device), buf[1:].view(B, T).to(device)
        _, loss = model(x, y)
        total += loss.item()
    return total / STEPS


names = sys.argv[1:] or sorted(f[:-3] for f in os.listdir("checkpoints") if f.endswith(".pt"))
tokens = np.memmap("data/val.bin", dtype=np.uint16, mode="r")

results = {}
print(f"{'run':<14} {'step':>5} {'params':>8} {'val loss':>9} {'perplexity':>11}")
for name in names:
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    loss = val_loss(model, tokens)
    results[name] = loss
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name:<14} {ckpt['step']:>5} {n_params/1e6:>7.2f}M {loss:>9.4f} {math.exp(loss):>11.1f}")

# Group runs by model type (remove the "_s<seed>" suffix) and summarise across seeds
groups = {}
for name, loss in results.items():
    groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(loss)
if any(len(v) > 1 for v in groups.values()):
    print(f"\n{'model':<14} {'seeds':>5} {'mean loss':>10} {'std':>7} {'perplexity':>11}")
    for model_name, losses in groups.items():
        std = statistics.stdev(losses) if len(losses) > 1 else 0.0
        mean = statistics.mean(losses)
        print(f"{model_name:<14} {len(losses):>5} {mean:>10.4f} {std:>7.4f} {math.exp(mean):>11.1f}")
