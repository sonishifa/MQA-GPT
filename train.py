"""
train.py - Train the GPT model (MHA or MQA) on WikiText-103.

Based on Karpathy's build-nanogpt training loop: AdamW, warmup + cosine learning
rate, gradient accumulation and gradient clipping.

Examples
    python train.py --name mha                          # MHA baseline
    python train.py --name mqa --n_kv_head 1            # MQA
    python train.py --name mqa --n_kv_head 1 --resume   # continue an interrupted run

Outputs
    checkpoints/<name>.pt        model, optimizer, data position and RNG state
    results/<name>_log.csv       loss, learning rate, gradient norm and speed per step
    results/<name>_config.json   all settings of the run
"""
import os, sys, json, time, math, csv, argparse

import numpy as np
import torch
from model import GPT, GPTConfig

# ---------------- Settings ----------------
p = argparse.ArgumentParser()
p.add_argument("--name", default="mha")                    # run name (used for all output files)
p.add_argument("--n_kv_head", type=int, default=8)         # 8 = MHA, 1 = MQA
p.add_argument("--n_layer", type=int, default=6)
p.add_argument("--n_head", type=int, default=8)
p.add_argument("--n_embd", type=int, default=256)
p.add_argument("--ffn_dim", type=int, default=1024)
p.add_argument("--block_size", type=int, default=256)
p.add_argument("--micro_batch", type=int, default=16)      # sequences per forward pass
p.add_argument("--total_batch", type=int, default=65536)   # tokens per optimizer step
p.add_argument("--max_steps", type=int, default=1500)
p.add_argument("--warmup_steps", type=int, default=100)
p.add_argument("--max_lr", type=float, default=1e-3)
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--val_steps", type=int, default=20)
p.add_argument("--ckpt_every", type=int, default=250)
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--resume", action="store_true", help="continue from checkpoints/<name>.pt")
p.add_argument("--overwrite", action="store_true", help="replace an existing run with this name")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)
ckpt_path = f"checkpoints/{args.name}.pt"
log_path = f"results/{args.name}_log.csv"
config_path = f"results/{args.name}_config.json"

# ---------------- Safety checks (never lose a finished run by mistake) ----------------
if args.resume and not os.path.exists(ckpt_path):
    sys.exit(f"--resume was given, but {ckpt_path} does not exist.")
if not args.resume and not args.overwrite and (os.path.exists(ckpt_path) or os.path.exists(log_path)):
    sys.exit(f"Run '{args.name}' already exists. Use --resume to continue it, "
             f"--overwrite to start it again, or choose another --name.")

torch.manual_seed(args.seed)


def sync():
    # mps runs asynchronously; wait for all GPU work before reading the clock
    if device == "mps":
        torch.mps.synchronize()


# ---------------- Data ----------------
class DataLoader:
    """Reads the token file in order. Every run sees the same tokens in the same order."""

    def __init__(self, path, B, T):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.B, self.T = B, T
        self.pos = 0

    def next_batch(self):
        B, T = self.B, self.T
        if self.pos + B * T + 1 > len(self.tokens):
            self.pos = 0                                      # end of data: start again
        buf = torch.from_numpy(self.tokens[self.pos:self.pos + B * T + 1].astype(np.int64))
        x = buf[:-1].view(B, T)                               # input tokens
        y = buf[1:].view(B, T)                                # targets = the next token
        self.pos += B * T
        return x, y


B, T = args.micro_batch, args.block_size
assert args.total_batch % (B * T) == 0
grad_accum = args.total_batch // (B * T)
train_loader = DataLoader("data/train.bin", B, T)
val_loader = DataLoader("data/val.bin", B, T)

# ---------------- Model and optimizer ----------------
config = GPTConfig(block_size=T, vocab_size=16000, n_layer=args.n_layer, n_head=args.n_head,
                   n_kv_head=args.n_kv_head, n_embd=args.n_embd, ffn_dim=args.ffn_dim)
model = GPT(config).to(device)
n_params = sum(p.numel() for p in model.parameters())

decay = [p for p in model.parameters() if p.dim() >= 2]       # weight matrices
no_decay = [p for p in model.parameters() if p.dim() < 2]     # biases and LayerNorm
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
    lr=args.max_lr, betas=(0.9, 0.95), eps=1e-8)


def get_lr(step):
    """Linear warmup, then cosine decay down to 10% of the peak learning rate."""
    min_lr = args.max_lr * 0.1
    if step < args.warmup_steps:
        return args.max_lr * (step + 1) / args.warmup_steps
    ratio = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    return min_lr + 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))) * (args.max_lr - min_lr)


@torch.no_grad()
def evaluate():
    """Average loss on the same first `val_steps` validation batches every time."""
    model.eval()
    val_loader.pos = 0
    total = 0.0
    for _ in range(args.val_steps):
        x, y = val_loader.next_batch()
        _, loss = model(x.to(device), y.to(device))
        total += loss.item()
    model.train()
    return total / args.val_steps


# ---------------- Checkpoints and resume ----------------
# Training has no random steps (no dropout, fixed data order); the RNG state is
# saved anyway so that a resumed run continues exactly like an uninterrupted one.
def get_rng_state():
    state = {"torch": torch.get_rng_state()}
    if device == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state):
    torch.set_rng_state(state["torch"])
    if device == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def save_ckpt(step):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "train_pos": train_loader.pos, "rng": get_rng_state(),
                "config": config.__dict__, "args": vars(args)}, ckpt_path)


start_step = 0
if args.resume:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # A resumed run must use exactly the same settings as the original run
    ignore = {"resume", "overwrite"}
    changed = {k: (ckpt["args"][k], v) for k, v in vars(args).items()
               if k not in ignore and k in ckpt["args"] and ckpt["args"][k] != v}
    if changed:
        sys.exit(f"Settings differ from the saved run (saved, now): {changed}")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    train_loader.pos = ckpt["train_pos"]
    if "rng" in ckpt:
        set_rng_state(ckpt["rng"])
    start_step = ckpt["step"] + 1
    print(f"Resumed from step {start_step}")
else:
    with open(config_path, "w") as f:
        json.dump({"args": vars(args), "model_config": config.__dict__, "n_params": n_params,
                   "device": device, "torch_version": torch.__version__}, f, indent=2)

log_file = open(log_path, "a" if args.resume else "w", newline="")
writer = csv.writer(log_file)
if not args.resume:
    writer.writerow(["step", "train_loss", "val_loss", "lr", "grad_norm", "tok_per_sec"])

print(f"Run: {args.name} | params: {n_params/1e6:.2f}M | "
      f"query heads: {args.n_head} | key/value heads: {args.n_kv_head}")
print(f"Grad accum: {grad_accum} | tokens/step: {args.total_batch} | "
      f"total tokens: {args.max_steps * args.total_batch / 1e6:.1f}M")

# ---------------- Training loop ----------------
train_start = time.time()
for step in range(start_step, args.max_steps):
    val_loss = ""
    if step % args.eval_every == 0 or step == args.max_steps - 1:
        val_loss = evaluate()
        print(f"step {step:5d} | val loss {val_loss:.4f}")

    sync()
    t0 = time.time()
    optimizer.zero_grad()
    loss_accum = torch.zeros((), device=device)
    for _ in range(grad_accum):
        x, y = train_loader.next_batch()
        _, loss = model(x.to(device), y.to(device))
        loss = loss / grad_accum              # average over the accumulated micro-batches
        loss_accum += loss.detach()
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    sync()
    dt = time.time() - t0
    loss_accum = loss_accum.item()
    tok_per_sec = args.total_batch / dt

    elapsed = time.time() - train_start
    eta_min = elapsed / (step - start_step + 1) * (args.max_steps - step - 1) / 60
    print(f"step {step:5d} | loss {loss_accum:.4f} | lr {lr:.2e} | norm {norm:.2f} | "
          f"{tok_per_sec:,.0f} tok/s | ETA {eta_min:.1f} min")
    writer.writerow([step, f"{loss_accum:.4f}",
                     f"{val_loss:.4f}" if val_loss != "" else "",
                     f"{lr:.6f}", f"{norm:.4f}", f"{tok_per_sec:.0f}"])
    log_file.flush()

    if (step + 1) % args.ckpt_every == 0:
        save_ckpt(step)

save_ckpt(args.max_steps - 1)
log_file.close()
print(f"Done in {(time.time() - train_start)/60:.1f} min. Checkpoint: {ckpt_path}")
