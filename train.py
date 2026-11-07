# train.py  (based on Karpathy's build-nanogpt training loop)
import os, time, math, csv, argparse
import numpy as np
import torch
from model import GPT, GPTConfig

# ---------------- Settings (command line se badal sakte ho) ----------------
p = argparse.ArgumentParser()
p.add_argument("--name", default="mha")              # run ka naam (logs/checkpoint isi naam se)
p.add_argument("--n_kv_head", type=int, default=8)   # 8 = MHA, 1 = MQA
p.add_argument("--n_layer", type=int, default=6)
p.add_argument("--n_head", type=int, default=8)
p.add_argument("--n_embd", type=int, default=256)
p.add_argument("--ffn_dim", type=int, default=1024)
p.add_argument("--block_size", type=int, default=256)
p.add_argument("--micro_batch", type=int, default=16)      # ek baar mein kitne sequences
p.add_argument("--total_batch", type=int, default=65536)   # ek step mein total tokens
p.add_argument("--max_steps", type=int, default=1500)
p.add_argument("--warmup_steps", type=int, default=100)
p.add_argument("--max_lr", type=float, default=1e-3)
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--val_steps", type=int, default=20)
p.add_argument("--ckpt_every", type=int, default=250)
p.add_argument("--resume", action="store_true")
p.add_argument("--seed", type=int, default=1337)
args = p.parse_args()

torch.manual_seed(args.seed)
device = "mps" if torch.backends.mps.is_available() else "cpu"
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)

def sync():
    # mps async chalta hai; timing se pehle saara kaam khatam hone do
    if device == "mps":
        torch.mps.synchronize()

# ---------------- Data loader ----------------
class DataLoader:
    """Token file ko sequence mein padhta hai. Har run mein same order = fair comparison."""
    def __init__(self, path, B, T):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.B, self.T = B, T
        self.pos = 0

    def next_batch(self):
        B, T = self.B, self.T
        if self.pos + B * T + 1 > len(self.tokens):
            self.pos = 0                                   # data khatam to shuru se
        buf = torch.from_numpy(self.tokens[self.pos:self.pos + B * T + 1].astype(np.int64))
        x = buf[:-1].view(B, T)    # input
        y = buf[1:].view(B, T)     # target = agla token (ek position aage)
        self.pos += B * T
        return x, y

B, T = args.micro_batch, args.block_size
assert args.total_batch % (B * T) == 0
grad_accum = args.total_batch // (B * T)
train_loader = DataLoader("data/train.bin", B, T)
val_loader = DataLoader("data/val.bin", B, T)

# ---------------- Model ----------------
config = GPTConfig(block_size=T, vocab_size=16000, n_layer=args.n_layer, n_head=args.n_head,
                   n_kv_head=args.n_kv_head, n_embd=args.n_embd, ffn_dim=args.ffn_dim)
model = GPT(config).to(device)
n_params = sum(p.numel() for p in model.parameters())

# ---------------- Optimizer (AdamW, Karpathy style) ----------------
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]      # weights
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]    # biases, LayerNorm
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
    lr=args.max_lr, betas=(0.9, 0.95), eps=1e-8)

def get_lr(step):
    min_lr = args.max_lr * 0.1
    if step < args.warmup_steps:                                   # warmup
        return args.max_lr * (step + 1) / args.warmup_steps
    ratio = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    return min_lr + 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))) * (args.max_lr - min_lr)

@torch.no_grad()
def evaluate():
    model.eval()
    val_loader.pos = 0                       # har baar same validation tokens
    total = 0.0
    for _ in range(args.val_steps):
        x, y = val_loader.next_batch()
        _, loss = model(x.to(device), y.to(device))
        total += loss.item()
    model.train()
    return total / args.val_steps

# ---------------- Checkpoint / resume ----------------
ckpt_path = f"checkpoints/{args.name}.pt"
log_path = f"results/{args.name}_log.csv"
start_step = 0

def save_ckpt(step):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "train_pos": train_loader.pos,
                "config": config.__dict__, "args": vars(args)}, ckpt_path)

if args.resume and os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_step = ckpt["step"] + 1
    train_loader.pos = ckpt["train_pos"]
    print(f"Resumed from step {start_step}")

log_file = open(log_path, "a" if start_step > 0 else "w", newline="")
writer = csv.writer(log_file)
if start_step == 0:
    writer.writerow(["step", "train_loss", "val_loss", "lr", "grad_norm", "tok_per_sec"])

print(f"Run: {args.name} | params: {n_params/1e6:.2f}M | n_kv_head: {args.n_kv_head}")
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
    loss_accum = 0.0
    for _ in range(grad_accum):
        x, y = train_loader.next_batch()
        _, loss = model(x.to(device), y.to(device))
        loss = loss / grad_accum
        loss_accum += loss.item()
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for g in optimizer.param_groups:
        g["lr"] = lr
    optimizer.step()
    sync()
    dt = time.time() - t0
    tok_per_sec = args.total_batch / dt

    elapsed = time.time() - train_start
    steps_done = step - start_step + 1
    eta_min = elapsed / steps_done * (args.max_steps - step - 1) / 60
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